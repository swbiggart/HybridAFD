// SPDX-License-Identifier: Apache-2.0
//! Pure HTTP/1.1 header parsing, authentication, DNS-rebinding Host/Origin guards,
//! and LAN bind policy for the DeepSeek-V4.1 `:28131` telemetry sidecar.
const std = @import("std");

pub const HeaderBlockError = error{
    HeadersTooLarge,
    BadRequest,
};

pub const RequestLine = struct {
    method: []const u8,
    path: []const u8,
    query: []const u8,
};

/// Return true ONLY when both a non-empty API key and explicit `AFD_STATS_BIND_LAN` opt-in
/// (`"1"` or `"true"`) are present. Always fails closed to loopback (`false`) without a key.
pub fn shouldBindLan(api_key: ?[]const u8, bind_lan_env: ?[]const u8) bool {
    const key = api_key orelse return false;
    if (key.len == 0) return false;
    const raw = bind_lan_env orelse return false;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
}

/// Validate that the buffered HTTP/1.x request contains a complete `\r\n\r\n` header block
/// with no bare CR/LF bytes inside any line, returning the slice up to (excluding) `\r\n\r\n`.
/// Rejects truncated requests (`HeadersTooLarge` when buffer filled) and LF-only/incomplete
/// requests (`BadRequest`) so header-based Host, Origin, and Authorization guards never fail open.
pub fn extractHeaderBlock(req: []const u8, buf_cap: usize) HeaderBlockError![]const u8 {
    const hdr_end = std.mem.indexOf(u8, req, "\r\n\r\n") orelse {
        if (req.len >= buf_cap) return error.HeadersTooLarge;
        return error.BadRequest;
    };
    const block = req[0..hdr_end];
    if (block.len == 0) return error.BadRequest;
    // Reject bare '\r' or '\n' not part of a '\r\n' delimiter.
    var it = std.mem.splitSequence(u8, block, "\r\n");
    while (it.next()) |line| {
        if (std.mem.indexOfAny(u8, line, "\r\n") != null) return error.BadRequest;
    }
    return block;
}

/// Constant-time Bearer token check over a validated CRLF header block.
pub fn hasValidApiKey(header_block: []const u8, expected_key: []const u8) bool {
    if (expected_key.len == 0) return false;
    var it = std.mem.splitSequence(u8, header_block, "\r\n");
    _ = it.next() orelse return false; // skip request line
    while (it.next()) |line| {
        if (line.len == 0) break;
        if (line[0] == ' ' or line[0] == '\t') return false; // reject obs-fold
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        // RFC 9112: no whitespace permitted between field-name and colon.
        if (!std.ascii.eqlIgnoreCase(line[0..colon], "authorization")) continue;
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (val.len < 7 or !std.ascii.eqlIgnoreCase(val[0..6], "bearer")) continue;
        if (val[6] != ' ' and val[6] != '\t') continue;
        const got = std.mem.trim(u8, val[6..], " \t");
        if (got.len != expected_key.len) continue;
        var diff: u8 = 0;
        for (got, expected_key) |a, k| diff |= a ^ k;
        if (diff == 0) return true;
    }
    return false;
}

/// Return true (forbidden) if any `Origin` header is present or any header line is malformed/obs-fold.
pub fn hasOriginHeader(header_block: []const u8) bool {
    var it = std.mem.splitSequence(u8, header_block, "\r\n");
    _ = it.next() orelse return true;
    while (it.next()) |line| {
        if (line.len == 0) break;
        if (line[0] == ' ' or line[0] == '\t') return true;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return true;
        const trimmed_name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(trimmed_name, "origin")) return true;
    }
    return false;
}

/// Fail-closed IPv4 loopback Host check for unauthenticated local sidecar requests.
/// Returns `true` (reject with 403) unless there is exactly one well-formed `Host:` header
/// whose host (after stripping optional `:port` and at most one trailing dot) is
/// `localhost` or `127.0.0.1`, with no obs-fold, whitespace-before-colon, or duplicate `Host`.
pub fn hasNonLoopbackHostHeader(header_block: []const u8) bool {
    var it = std.mem.splitSequence(u8, header_block, "\r\n");
    _ = it.next() orelse return true;
    var host_count: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) break;
        if (line[0] == ' ' or line[0] == '\t') return true; // obs-fold
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return true;
        const raw_name = line[0..colon];
        const trimmed_name = std.mem.trim(u8, raw_name, " \t");
        if (!std.ascii.eqlIgnoreCase(trimmed_name, "host")) continue;
        // Reject whitespace before colon (e.g. "Host : evil.example").
        if (raw_name.len != 4) return true;
        host_count += 1;
        if (host_count > 1) return true; // reject duplicate Host headers

        const raw_val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (raw_val.len == 0) return true;

        var hdr_host = raw_val;
        if (std.mem.indexOfScalar(u8, raw_val, ':')) |pcolon| {
            hdr_host = raw_val[0..pcolon];
            const port_s = raw_val[pcolon + 1 ..];
            if (port_s.len == 0 or port_s.len > 5) return true;
            for (port_s) |ch| {
                if (!std.ascii.isDigit(ch)) return true;
            }
            const port_val = std.fmt.parseInt(u32, port_s, 10) catch return true;
            if (port_val == 0 or port_val > 65535) return true;
        }
        // Strip at most one trailing dot (FQDN form: `localhost.`, `127.0.0.1.`).
        if (hdr_host.len > 0 and hdr_host[hdr_host.len - 1] == '.') {
            hdr_host = hdr_host[0 .. hdr_host.len - 1];
        }
        if (!(std.ascii.eqlIgnoreCase(hdr_host, "localhost") or
            std.mem.eql(u8, hdr_host, "127.0.0.1")))
        {
            return true;
        }
    }
    return host_count != 1;
}

pub fn parseRequestLine(header_block: []const u8) RequestLine {
    const line_end = std.mem.indexOf(u8, header_block, "\r\n") orelse header_block.len;
    const line = header_block[0..line_end];
    const sp1 = std.mem.indexOfScalar(u8, line, ' ') orelse return .{ .method = "", .path = "", .query = "" };
    const method = line[0..sp1];
    const rest = std.mem.trimStart(u8, line[sp1 + 1 ..], " ");
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
    const target = rest[0..sp2];
    if (std.mem.indexOfScalar(u8, target, '?')) |q| {
        return .{ .method = method, .path = target[0..q], .query = target[q + 1 ..] };
    }
    return .{ .method = method, .path = target, .query = "" };
}

pub fn parseQueryInt(query: []const u8, key: []const u8) c_int {
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (std.mem.startsWith(u8, pair, key)) {
            const rest = pair[key.len..];
            if (rest.len == 0) return -1;
            return std.fmt.parseInt(c_int, rest, 10) catch -1;
        }
    }
    return -1;
}

test "shouldBindLan requires both non-empty API key and explicit LAN opt-in" {
    try std.testing.expect(!shouldBindLan(null, null));
    try std.testing.expect(!shouldBindLan("", "1"));
    try std.testing.expect(!shouldBindLan("secret", null));
    try std.testing.expect(!shouldBindLan("secret", ""));
    try std.testing.expect(!shouldBindLan("secret", "0"));
    try std.testing.expect(!shouldBindLan("secret", "false"));
    try std.testing.expect(shouldBindLan("secret", "1"));
    try std.testing.expect(shouldBindLan("secret", "true"));
    try std.testing.expect(shouldBindLan("secret", "TRUE"));
}

test "extractHeaderBlock rejects truncated, LF-only, and bare-CR requests" {
    // Valid CRLFCRLF request
    const ok = try extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\n\r\n", 4096);
    try std.testing.expectEqualStrings("GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1:28131", ok);

    // Oversized request target pushing Host/Origin past buffer cap -> HeadersTooLarge (431)
    var big: [4096]u8 = undefined;
    @memset(&big, 'A');
    @memcpy(big[0..16], "GET /afd_stats?x");
    try std.testing.expectError(error.HeadersTooLarge, extractHeaderBlock(&big, big.len));

    // LF-only request -> BadRequest (400)
    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\nHost: evil.example\n\n", 4096),
    );

    // Bare LF and bare CR smuggled inside CRLFCRLF request -> BadRequest (400)
    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: localhost\nHost: evil.example\r\n\r\n", 4096),
    );
    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: localhost\rHost: evil.example\r\n\r\n", 4096),
    );

    // Incomplete headers shorter than buffer -> BadRequest (400)
    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: localhost\r\n", 4096),
    );
}

test "hasNonLoopbackHostHeader enforces strict single IPv4 loopback Host" {
    const allowed = [_][]const u8{
        "GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1",
        "GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1:28131",
        "GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1.:28131",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost",
        "GET /afd_stats HTTP/1.1\r\nHost: LOCALHOST:28131",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost.:28131",
    };
    for (allowed) |req| {
        try std.testing.expect(!hasNonLoopbackHostHeader(req));
    }

    const rejected = [_][]const u8{
        // DNS rebinding / remote host
        "GET /afd_stats HTTP/1.1\r\nHost: evil.example",
        "GET /afd_stats HTTP/1.1\r\nHost: evil.example:28131",
        // Missing Host header (fail closed)
        "GET /afd_stats HTTP/1.1\r\nAccept: */*",
        // Duplicate Host after valid Host
        "GET /afd_stats HTTP/1.1\r\nHost: localhost\r\nHost: evil.example",
        // Whitespace before colon
        "GET /afd_stats HTTP/1.1\r\nHost : localhost",
        // Obs-fold continuation
        "GET /afd_stats HTTP/1.1\r\nHost: localhost\r\n evil.example",
        // Double trailing dot
        "GET /afd_stats HTTP/1.1\r\nHost: localhost..",
        // Invalid port
        "GET /afd_stats HTTP/1.1\r\nHost: localhost:0",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost:99999",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost:abc",
        // IPv6 literal on AF_INET-only listener
        "GET /afd_stats HTTP/1.1\r\nHost: [::1]:28131",
    };
    for (rejected) |req| {
        try std.testing.expect(hasNonLoopbackHostHeader(req));
    }
}

test "hasOriginHeader catches Origin, whitespace-before-colon, and obs-fold" {
    try std.testing.expect(!hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131"));
    try std.testing.expect(hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\nOrigin: http://evil.example"));
    try std.testing.expect(hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\nOrigin : http://evil.example"));
    try std.testing.expect(hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\n obs-fold"));
}

test "hasValidApiKey verifies exact constant-time Bearer token" {
    const req_ok = "GET /afd_stats HTTP/1.1\r\nHost: 192.0.2.10:28131\r\nAuthorization: Bearer top-secret-key";
    try std.testing.expect(hasValidApiKey(req_ok, "top-secret-key"));
    try std.testing.expect(!hasValidApiKey(req_ok, "top-secret-keY"));
    try std.testing.expect(!hasValidApiKey(req_ok, ""));
    try std.testing.expect(!hasValidApiKey(
        "GET /afd_stats HTTP/1.1\r\nHost: 192.0.2.10:28131\r\nAuthorization : Bearer top-secret-key",
        "top-secret-key",
    ));
}
