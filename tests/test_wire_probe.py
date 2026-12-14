#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PR 1.1 Wire Protocol, Weightless `--probe-only` Worker & Telemetry tests."""
from __future__ import annotations

import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli import monitor_cmd, serve_cmd, worker_cmd  # noqa: E402
from cli.errors import ERROR_REGISTRY, HybridAFDError  # noqa: E402
from cli.main import build_parser  # noqa: E402

HDR_FMT = "<IHHII"
HDR_SIZE = struct.calcsize(HDR_FMT)
HELLO_RESP_FMT = "<II"
MODEL_INFO_FMT = "<8I"
BENCH_PROBE_REQ_FMT = "<4I"
BENCH_PROBE_RESP_FMT = "<IIQ"


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _rpc(
    sock: socket.socket,
    op: int,
    payload: bytes = b"",
    *,
    magic: int = serve_cmd.AFD_WIRE_MAGIC,
    flags: int = 0,
    seq: int = 1,
) -> tuple[int, int, int, bytes]:
    sock.sendall(struct.pack(HDR_FMT, magic, op, flags, seq, len(payload)) + payload)
    rmagic, rop, rflags, rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(sock, HDR_SIZE))
    body = _recv_exact(sock, rlen) if rlen > 0 else b""
    return rmagic, rop, rflags, body


def _pick_free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def _wait_tcp_ready(host: str, port: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            s = socket.create_connection((host, port), timeout=0.2)
            s.close()
            return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"TCP listener {host}:{port} did not become ready within {timeout_s}s")


def _assert_socket_closed(test_case: unittest.TestCase, sock: socket.socket) -> None:
    try:
        rem = sock.recv(16)
        test_case.assertEqual(rem, b"")
    except ConnectionResetError:
        pass  # macOS sends TCP RST when server closes socket with unread unauth payload


def _close_proc(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()


class TestWireProtocolAndCliContract(unittest.TestCase):
    """Cross-language protocol constant sync, AGENTS.md error-table sync, and CLI unit tests."""

    def test_protocol_constants_synchronized_across_c_zig_and_python(self) -> None:
        proto_h = (REPO_ROOT / "proto" / "afd_protocol.h").read_text(encoding="utf-8")
        wire_zig = (REPO_ROOT / "metal" / "common" / "wire.zig").read_text(encoding="utf-8")
        proto_test = (REPO_ROOT / "proto" / "afd_protocol_test.zig").read_text(encoding="utf-8")
        cuda_client = (REPO_ROOT / "cuda" / "afd_client.h").read_text(encoding="utf-8")

        coord_common_zig = (REPO_ROOT / "coordinators" / "common" / "afd_client.zig").read_text(encoding="utf-8")
        coord_files = [
            p for p in sorted((REPO_ROOT / "coordinators").glob("*/cuda_afd.zig"))
            if "AFD_CAP_WORKER_INFO" in p.read_text(encoding="utf-8")
        ]

        for name in (
            "AFD_STATUS_BUSY",
            "AFD_OP_BENCH_PROBE",
            "AFD_OP_TUNING_DIGEST",
            "AFD_CAP_BENCH_PROBE",
            "AFD_CAP_TUNING_DIGEST",
            "AFD_CAP_PROBE_ONLY",
            "AFD_MAX_BENCH_PROBE_BYTES",
            "AFD_PROBE_IDLE_WINDOW_NS",
        ):
            self.assertIn(name, proto_h, f"{name} missing from proto/afd_protocol.h")
            self.assertIn(name, wire_zig, f"{name} missing from metal/common/wire.zig")
            self.assertIn(name, coord_common_zig, f"{name} missing from coordinators/common/afd_client.zig")
            self.assertIn(name, proto_test, f"{name} missing from proto/afd_protocol_test.zig")

        for cf in coord_files:
            ctxt = cf.read_text(encoding="utf-8")
            self.assertIn('@import("afd_common")', ctxt, f"afd_common import missing from {cf.relative_to(REPO_ROOT)}")

        # cuda/afd_client.h must declare AFD_CAP_PROBE_ONLY and refuse probe-only workers on MODEL_INFO
        self.assertIn("AFD_CAP_PROBE_ONLY", cuda_client)
        self.assertIn("0x00000100u", cuda_client)
        self.assertIn("mi.cap_flags & AFD_CAP_PROBE_ONLY", cuda_client)

        # All Metal workers with WORKER_INFO must unify caps with common_wire and expand jbuf to 4096
        worker_files = sorted((REPO_ROOT / "metal").glob("*_moe_worker.zig"))
        worker_files.extend(sorted((REPO_ROOT / "metal" / "worker").glob("*.zig")))
        for wf in worker_files:
            wtxt = wf.read_text(encoding="utf-8")
            if "buildWorkerInfoJson" in wtxt:
                if wf.name == "afd_moe_worker.zig":
                    # Dispatch moved into metal/worker/{tcp_handler,probe_daemon}.zig
                    self.assertIn("common_wire.AFD_CAP_PROBE_ONLY", wtxt, f"missing common_wire cap in {wf.name}")
                    self.assertNotIn("var jbuf: [1536]u8 = undefined;", wtxt, f"stale 1536 jbuf in {wf.name}")
                    continue
                if wf.name != "tcp_handler.zig":
                    self.assertIn("common_wire.AFD_CAP_PROBE_ONLY", wtxt, f"missing common_wire cap in {wf.name}")
                self.assertTrue(
                    "var jbuf: [4096]u8 = undefined;" in wtxt or "var jbuf: [8192]u8 = undefined;" in wtxt,
                    f"jbuf not >=4096 in {wf.name}",
                )
                self.assertNotIn("var jbuf: [1536]u8 = undefined;", wtxt, f"stale 1536 jbuf in {wf.name}")

        # serve_cmd & monitor_cmd constants match proto/afd_protocol.h
        self.assertEqual(serve_cmd.AFD_STATUS_BUSY, 4)
        self.assertEqual(serve_cmd.AFD_OP_BENCH_PROBE, 9)
        self.assertEqual(serve_cmd.AFD_OP_TUNING_DIGEST, 10)
        self.assertEqual(serve_cmd.AFD_CAP_BENCH_PROBE, 0x00000040)
        self.assertEqual(serve_cmd.AFD_CAP_TUNING_DIGEST, 0x00000080)
        self.assertEqual(serve_cmd.AFD_CAP_PROBE_ONLY, 0x00000100)
        self.assertEqual(serve_cmd.AFD_MAX_BENCH_PROBE_BYTES, 4 * 1024 * 1024)
        self.assertEqual(serve_cmd.AFD_PROBE_IDLE_WINDOW_NS, 5_000_000_000)

        self.assertEqual(monitor_cmd.AFD_STATUS_BUSY, 4)
        self.assertEqual(monitor_cmd.AFD_OP_BENCH_PROBE, 9)
        self.assertEqual(monitor_cmd.AFD_OP_TUNING_DIGEST, 10)
        self.assertEqual(monitor_cmd.AFD_CAP_BENCH_PROBE, 0x00000040)
        self.assertEqual(monitor_cmd.AFD_CAP_TUNING_DIGEST, 0x00000080)
        self.assertEqual(monitor_cmd.AFD_CAP_PROBE_ONLY, 0x00000100)

    def test_agents_md_error_table_matches_cli_errors_registry(self) -> None:
        agents_path = REPO_ROOT / "AGENTS.md"
        if not agents_path.is_file():
            self.skipTest("AGENTS.md not present in exported tree")
        agents_md = agents_path.read_text(encoding="utf-8")
        rows = re.findall(r"^\|\s*`(ERR_[A-Z0-9_]+)`\s*\|\s*`(\d+)`\s*\|", agents_md, flags=re.MULTILINE)
        doc_map = {code: int(exit_code) for code, exit_code in rows}
        reg_map = {code: spec.exit_code for code, spec in ERROR_REGISTRY.items()}
        self.assertEqual(doc_map, reg_map, "AGENTS.md §4 error table drifted from cli/errors.py")

    def test_worker_probe_only_cli_dry_run_and_validation(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["worker", "--probe-only", "--dry-run", "--json"])
        res = worker_cmd.run_worker_cmd(
            args,
            mac_probe_fn=lambda: {"os": "Darwin", "ram_gib": 512.0, "wired_limit_mb": 0, "swap_used_mb": 0.0, "chip_slug": "apple_m5_ultra"},
            lan_ip_fn=lambda: "192.0.2.42",
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["probe_only"])
        self.assertEqual(res["est_mac_gib"], 0.0)
        self.assertEqual(res["bind"], "192.0.2.42:29950")
        self.assertTrue(res["token_generated"])
        self.assertTrue(res["bench_probe_enabled"])
        self.assertIn("--probe-only", res["command"])
        self.assertNotIn("--model", res["command"])
        self.assertNotIn("--ckpt", res["command"])
        self.assertNotIn("--weights", res["command"])
        self.assertNotIn("--start-layer", res["command"])
        self.assertNotIn("--local-layers", res["command"])

        human = worker_cmd.format_worker_human(res)
        self.assertIn("PROBE-ONLY", human)
        self.assertIn("192.0.2.42:29950", human)
        self.assertIn(res["token"], human)

        # --probe-only rejects --model / --weights / --local-layers / --ep-world 2
        for bad_argv in (
            ["worker", "--probe-only", "--model", "deepseek-v41-flash", "--dry-run"],
            ["worker", "--probe-only", "--weights", "/tmp/w", "--dry-run"],
            ["worker", "--probe-only", "--local-layers", "10", "--dry-run"],
            ["worker", "--probe-only", "--ep-world", "2", "--dry-run"],
        ):
            with self.assertRaises(HybridAFDError) as ctx:
                worker_cmd.run_worker_cmd(parser.parse_args(bad_argv), lan_ip_fn=lambda: "127.0.0.1")
            self.assertEqual(ctx.exception.code, "ERR_INVALID_ARGS")

        # --probe-only --unsafe-no-auth disables bench probe and skips token generation
        args_noauth = parser.parse_args(["worker", "--probe-only", "--unsafe-no-auth", "--dry-run"])
        res_noauth = worker_cmd.run_worker_cmd(
            args_noauth,
            mac_probe_fn=lambda: {"os": "Linux"},
            lan_ip_fn=lambda: "127.0.0.1",
        )
        self.assertFalse(res_noauth["bench_probe_enabled"])
        self.assertFalse(res_noauth["token_generated"])
        self.assertIn("--unsafe-no-auth", res_noauth["command"])

        # Normal worker without --model still fails with ERR_INVALID_ARGS
        with self.assertRaises(HybridAFDError) as ctx:
            worker_cmd.run_worker_cmd(parser.parse_args(["worker", "--dry-run"]))
        self.assertEqual(ctx.exception.code, "ERR_INVALID_ARGS")

    def test_serve_refuses_probe_only_worker_cap_bit(self) -> None:
        # 1. Mock TCP server advertising AFD_CAP_PROBE_ONLY
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _serve_once() -> None:
            try:
                conn, _ = srv.accept()
                with conn:
                    # HELLO
                    rmagic, rop, _rf, rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(conn, HDR_SIZE))
                    if rlen:
                        _recv_exact(conn, rlen)
                    body = struct.pack(HELLO_RESP_FMT, 0, serve_cmd.AFD_PROTO_VERSION)
                    conn.sendall(struct.pack(HDR_FMT, rmagic, rop, 0, rseq, len(body)) + body)
                    # MODEL_INFO with AFD_CAP_PROBE_ONLY
                    rmagic, rop, _rf, rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(conn, HDR_SIZE))
                    if rlen:
                        _recv_exact(conn, rlen)
                    caps = serve_cmd.AFD_CAP_WORKER_INFO | serve_cmd.AFD_CAP_PROBE_ONLY | serve_cmd.AFD_CAP_AUTH_REQUIRED
                    mi = struct.pack(MODEL_INFO_FMT, 0, 0, 0, 0, 0, 0, caps, serve_cmd.AFD_PROTO_VERSION)
                    conn.sendall(struct.pack(HDR_FMT, rmagic, rop, 0, rseq, len(mi)) + mi)
            finally:
                srv.close()

        t = threading.Thread(target=_serve_once, daemon=True)
        t.start()

        with self.assertRaises(HybridAFDError) as ctx:
            serve_cmd.probe_worker_tcp("127.0.0.1", port, magic=serve_cmd.AFD_WIRE_MAGIC, token="tok")
        self.assertEqual(ctx.exception.code, "ERR_WORKER_UNREACHABLE")
        self.assertTrue(ctx.exception.details.get("probe_only"))
        self.assertIn("probe-only", ctx.exception.message.lower())
        t.join(timeout=2.0)

        # 2. run_serve_cmd also refuses mocked probe returning AFD_CAP_PROBE_ONLY
        parser = build_parser()
        s_args = parser.parse_args([
            "serve",
            "--model", "deepseek-v41-flash",
            "--weights", "/tmp/nonexistent-gpu-dir",
            "--worker", f"127.0.0.1:{port}",
            "--dry-run",
        ])
        with self.assertRaises(HybridAFDError) as ctx2:
            serve_cmd.run_serve_cmd(
                s_args,
                gpu_probe_fn=lambda: {"driver_ok": False},
                worker_probe_fn=lambda *_a, **_kw: {
                    "reachable": True,
                    "wire_version": 1,
                    "rtt_ms": 0.2,
                    "model_info": {"total_layers": 0, "cap_flags": serve_cmd.AFD_CAP_PROBE_ONLY},
                },
            )
        self.assertEqual(ctx2.exception.code, "ERR_WORKER_UNREACHABLE")
        self.assertTrue(ctx2.exception.details.get("probe_only"))


class TestLiveProbeOnlyWorkerLoopback(unittest.TestCase):
    """End-to-end live loopback verification against `.build/bin/hybridafd-mac-worker --probe-only`."""

    WORKER_BIN = REPO_ROOT / ".build" / "bin" / "hybridafd-mac-worker"

    @classmethod
    def setUpClass(cls) -> None:
        if sys.platform != "darwin" or not cls.WORKER_BIN.is_file():
            raise unittest.SkipTest(f"Native macOS worker binary not built at {cls.WORKER_BIN}")

    def _spawn_probe_worker(self, *, token: str | None, unsafe_no_auth: bool = False) -> tuple[subprocess.Popen[bytes], int]:
        port = _pick_free_port()
        argv = [str(self.WORKER_BIN), "--probe-only", "--bind", "127.0.0.1", "--port", str(port)]
        if unsafe_no_auth:
            argv.append("--unsafe-no-auth")
        env = os.environ.copy()
        env.pop("HYBRIDAFD_TOKEN", None)
        env.pop("AFD_TOKEN", None)
        if token is not None:
            env["HYBRIDAFD_TOKEN"] = token
        proc = subprocess.Popen(argv, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            _wait_tcp_ready("127.0.0.1", port, timeout_s=5.0)
        except Exception:
            proc.kill()
            proc.wait()
            raise
        return proc, port

    def test_authenticated_probe_only_lifecycle(self) -> None:
        token = "pr11-test-secret-token"
        proc, port = self._spawn_probe_worker(token=token)
        try:
            # 1. Unauthenticated BENCH_PROBE before HELLO -> payload-less AFD_OP_ERR + socket closed
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                breq = struct.pack(BENCH_PROBE_REQ_FMT, 0, 0, 0, 0)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, breq)
                self.assertEqual(rop, serve_cmd.AFD_OP_ERR)
                self.assertEqual(body, b"")
                _assert_socket_closed(self, s)

            # 2. Unauthenticated TUNING_DIGEST before HELLO -> payload-less AFD_OP_ERR + socket closed
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_TUNING_DIGEST, b'{"quant":"mxfp4","shape":"dsv41"}')
                self.assertEqual(rop, serve_cmd.AFD_OP_ERR)
                self.assertEqual(body, b"")
                _assert_socket_closed(self, s)

            # 3. Wrong token rejected with AFD_STATUS_UNAUTHORIZED
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_HELLO, b"wrong-token")
                self.assertEqual(rop, serve_cmd.AFD_OP_HELLO)
                status, wver = struct.unpack(HELLO_RESP_FMT, body)
                self.assertEqual(status, serve_cmd.AFD_STATUS_UNAUTHORIZED)
                self.assertEqual(wver, 1)

            # 4. serve_cmd.probe_worker_tcp refuses AFD_CAP_PROBE_ONLY live!
            with self.assertRaises(HybridAFDError) as ctx:
                serve_cmd.probe_worker_tcp("127.0.0.1", port, magic=serve_cmd.AFD_WIRE_MAGIC, token=token)
            self.assertEqual(ctx.exception.code, "ERR_WORKER_UNREACHABLE")
            self.assertTrue(ctx.exception.details.get("probe_only"))

            # 5. Authenticated session: MODEL_INFO, WORKER_INFO, PING, BENCH_PROBE (0..3 + caps), TUNING_DIGEST
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_HELLO, token.encode("utf-8"), seq=1)
                self.assertEqual(rop, serve_cmd.AFD_OP_HELLO)
                self.assertEqual(struct.unpack(HELLO_RESP_FMT, body), (0, 1))

                # MODEL_INFO: zeroed dims + AFD_CAP_PROBE_ONLY + AFD_CAP_BENCH_PROBE + AFD_CAP_TUNING_DIGEST
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_MODEL_INFO, seq=2)
                self.assertEqual(rop, serve_cmd.AFD_OP_MODEL_INFO)
                hd, idim, nexp, topk, tlayers, fp4m, caps, wver = struct.unpack(MODEL_INFO_FMT, body)
                self.assertEqual((hd, idim, nexp, topk, tlayers, fp4m, wver), (0, 0, 0, 0, 0, 0, 1))
                expected_caps = (
                    serve_cmd.AFD_CAP_WORKER_INFO
                    | serve_cmd.AFD_CAP_AUTH_REQUIRED
                    | serve_cmd.AFD_CAP_BENCH_PROBE
                    | serve_cmd.AFD_CAP_TUNING_DIGEST
                    | serve_cmd.AFD_CAP_PROBE_ONLY
                )
                self.assertEqual(caps & expected_caps, expected_caps)

                # WORKER_INFO: valid JSON with all new fields + per-connection lo0
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_WORKER_INFO, seq=3)
                self.assertEqual(rop, serve_cmd.AFD_OP_WORKER_INFO)
                winfo = json.loads(body.decode("utf-8"))
                self.assertTrue(winfo["probe_only"])
                self.assertEqual(winfo["nic_iface"], "lo0")
                self.assertEqual(winfo["nic_media"], "loopback")
                self.assertGreater(winfo["nic_mtu"], 0)
                self.assertEqual(winfo["mac_wired_gib"], 0.0)
                for req_key in (
                    "sku_id", "gpu_cores", "total_ram_gib", "usable_wired_gib",
                    "mac_wired_gib", "wired_limit_mb", "swap_used_mb", "low_power_mode",
                    "dram_floor_GB_s", "tuning_sha256", "nic_iface", "nic_media",
                    "nic_mtu", "nic_link_Gbps", "supported_quants", "ep_world",
                    "ep_transport", "ep_peer_rtt_p50_us", "ep_peer_bw_GB_s",
                ):
                    self.assertIn(req_key, winfo, f"Missing {req_key} in AFD_OP_WORKER_INFO")

                # BENCH_PROBE kind=0 (echo_rtt)
                tx0 = b"hello-probe-0" * 8
                req0 = struct.pack(BENCH_PROBE_REQ_FMT, 0, len(tx0), len(tx0), 1) + tx0
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req0, seq=4)
                self.assertEqual(rop, serve_cmd.AFD_OP_BENCH_PROBE)
                st, rx_len, recv_ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((st, rx_len), (0, len(tx0)))
                self.assertEqual(body[16:], tx0)
                self.assertGreaterEqual(recv_ns, 0)

                # BENCH_PROBE kind=1 (uplink_sink)
                tx1 = bytes([0x3C]) * 65536
                req1 = struct.pack(BENCH_PROBE_REQ_FMT, 1, len(tx1), 0, 1) + tx1
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req1, seq=5)
                st, rx_len, _ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((st, rx_len, len(body)), (0, 0, 16))

                # BENCH_PROBE kind=2 (downlink_src)
                req2 = struct.pack(BENCH_PROBE_REQ_FMT, 2, 0, 65536, 1)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req2, seq=6)
                st, rx_len, _ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((st, rx_len, len(body)), (0, 65536, 16 + 65536))
                self.assertEqual(body[16], 0xA5)

                # BENCH_PROBE kind=3 (bidir_echo, 256 KiB)
                tx3 = os.urandom(262144)
                req3 = struct.pack(BENCH_PROBE_REQ_FMT, 3, len(tx3), len(tx3), 0) + tx3
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req3, seq=7)
                st, rx_len, _ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((st, rx_len), (0, len(tx3)))
                self.assertEqual(body[16:], tx3)

                # P2-2: rx_bytes > tx_bytes with flags=0 MUST deterministically zero [tx_bytes..rx_bytes)
                # (prior probe wrote non-zero bytes across scratch; verify zero leakage!)
                seed_tx = b"\x5A" * 4096
                _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, struct.pack(BENCH_PROBE_REQ_FMT, 1, len(seed_tx), 0, 0) + seed_tx, seq=70)
                short_tx = b"\x42" * 64
                req_pad = struct.pack(BENCH_PROBE_REQ_FMT, 0, len(short_tx), 4096, 0) + short_tx
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req_pad, seq=71)
                st, rx_len, _ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((rop, st, rx_len), (serve_cmd.AFD_OP_BENCH_PROBE, 0, 4096))
                self.assertEqual(body[16 : 16 + 64], short_tx)
                self.assertEqual(body[16 + 64 :], b"\x00" * (4096 - 64))

                # P2-4: non-zero reserved flags bits (0xFFFFFFFE) rejected with AFD_STATUS_INVALID_REQ (draining tx_bytes)
                bad_flags_tx = b"\x99" * 64
                req_bad_flags = struct.pack(BENCH_PROBE_REQ_FMT, 0, len(bad_flags_tx), 64, 0xFFFFFFFE) + bad_flags_tx
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req_bad_flags, seq=72)
                st, rx_len, _ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((rop, st, rx_len, len(body)), (serve_cmd.AFD_OP_BENCH_PROBE, serve_cmd.AFD_STATUS_INVALID_REQ, 0, 16))

                # BENCH_PROBE 4 MiB cap enforcement (rx_bytes = 4 MiB + 1 -> INVALID_REQ, framing stays alive)
                over_rx = struct.pack(BENCH_PROBE_REQ_FMT, 2, 0, serve_cmd.AFD_MAX_BENCH_PROBE_BYTES + 1, 0)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, over_rx, seq=8)
                st, rx_len, _ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((st, rx_len), (serve_cmd.AFD_STATUS_INVALID_REQ, 0))

                # TUNING_DIGEST tuned vs untuned + path traversal rejection
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_TUNING_DIGEST, b'{"quant":"mxfp4","shape":"dsv41"}', seq=9)
                self.assertEqual(rop, serve_cmd.AFD_OP_TUNING_DIGEST)
                td = json.loads(body.decode("utf-8"))
                self.assertIn("tuned", td)
                self.assertIn("dram_floor_GB_s", td)
                if td["tuned"]:
                    self.assertEqual(len(td["sha256"]), 64)
                    self.assertGreater(len(td["entries"]), 0)

                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_TUNING_DIGEST, b'{"quant":"mxfp4","shape":"nonexistent_shape_xyz"}', seq=10)
                self.assertEqual(rop, serve_cmd.AFD_OP_TUNING_DIGEST)
                td_u = json.loads(body.decode("utf-8"))
                self.assertFalse(td_u["tuned"])
                self.assertIn("dram_floor_GB_s", td_u)

                # Path traversal selector rejected cleanly with AFD_OP_ERR while keeping connection alive
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_TUNING_DIGEST, b'{"quant":"../etc","shape":"dsv41"}', seq=11)
                self.assertEqual(rop, serve_cmd.AFD_OP_ERR)
                self.assertEqual(body, b"")

                # PING after rejected selector proves framing is intact
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_PING, b"alive", seq=12)
                self.assertEqual((rop, body), (serve_cmd.AFD_OP_PING, b"alive"))

                # MOE_REQ rejected cleanly in --probe-only mode
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_MOE_REQ, b"\x00" * 8, seq=13)
                self.assertEqual(rop, serve_cmd.AFD_OP_ERR)

            # 6. Concurrent probe BUSY guard: conn A holds probe_busy mid-tx while conn B probes
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sa, \
                 socket.create_connection(("127.0.0.1", port), timeout=5.0) as sb:
                sa.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sb.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                _rpc(sa, serve_cmd.AFD_OP_HELLO, token.encode("utf-8"), seq=1)
                _rpc(sb, serve_cmd.AFD_OP_HELLO, token.encode("utf-8"), seq=1)

                # Conn A sends header + 16B req + half of 64 KiB tx_bytes and pauses
                total_tx = 65536
                half_tx = total_tx // 2
                hdr_a = struct.pack(HDR_FMT, serve_cmd.AFD_WIRE_MAGIC, serve_cmd.AFD_OP_BENCH_PROBE, 0, 2, 16 + total_tx)
                req_a = struct.pack(BENCH_PROBE_REQ_FMT, 1, total_tx, 0, 0)
                sa.sendall(hdr_a + req_a + (b"\x11" * half_tx))
                time.sleep(0.05)

                # Conn B sends a probe while A owns probe_busy -> MUST get AFD_STATUS_BUSY!
                req_b = struct.pack(BENCH_PROBE_REQ_FMT, 0, 64, 64, 0) + (b"\x22" * 64)
                _m, rop_b, _f, body_b = _rpc(sb, serve_cmd.AFD_OP_BENCH_PROBE, req_b, seq=2)
                self.assertEqual(rop_b, serve_cmd.AFD_OP_BENCH_PROBE)
                st_b, rx_b, _ns_b = struct.unpack(BENCH_PROBE_RESP_FMT, body_b[:16])
                self.assertEqual((st_b, rx_b), (serve_cmd.AFD_STATUS_BUSY, 0))

                # Finish Conn A -> returns OK
                sa.sendall(b"\x11" * (total_tx - half_tx))
                _m, rop_a, _f, _s, rlen_a = struct.unpack(HDR_FMT, _recv_exact(sa, HDR_SIZE))
                body_a = _recv_exact(sa, rlen_a)
                st_a, rx_a, _ns_a = struct.unpack(BENCH_PROBE_RESP_FMT, body_a[:16])
                self.assertEqual((rop_a, st_a, rx_a), (serve_cmd.AFD_OP_BENCH_PROBE, 0, 0))

                # After Conn A releases probe_busy, Conn B succeeds!
                _m, rop_b2, _f, body_b2 = _rpc(sb, serve_cmd.AFD_OP_BENCH_PROBE, req_b, seq=3)
                st_b2, rx_b2, _ = struct.unpack(BENCH_PROBE_RESP_FMT, body_b2[:16])
                self.assertEqual((rop_b2, st_b2, rx_b2), (serve_cmd.AFD_OP_BENCH_PROBE, 0, 64))

        finally:
            _close_proc(proc)

    def test_unsafe_no_auth_disables_bench_probe_and_prevents_amplification(self) -> None:
        proc, port = self._spawn_probe_worker(token=None, unsafe_no_auth=True)
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_MODEL_INFO, seq=1)
                self.assertEqual(rop, serve_cmd.AFD_OP_MODEL_INFO)
                _hd, _id, _ne, _tk, _tl, _fp4, caps, _wv = struct.unpack(MODEL_INFO_FMT, body)
                self.assertTrue(caps & serve_cmd.AFD_CAP_PROBE_ONLY)
                self.assertEqual(caps & serve_cmd.AFD_CAP_BENCH_PROBE, 0)
                self.assertEqual(caps & serve_cmd.AFD_CAP_AUTH_REQUIRED, 0)

                # Attempt 4 MiB downlink amplification -> UNAUTHORIZED + rx_bytes=0, draining tx cleanly
                req = struct.pack(BENCH_PROBE_REQ_FMT, 2, 128, serve_cmd.AFD_MAX_BENCH_PROBE_BYTES, 0) + (b"\x77" * 128)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req, seq=2)
                self.assertEqual(rop, serve_cmd.AFD_OP_BENCH_PROBE)
                self.assertEqual(len(body), 16)
                st, rx_len, recv_ns = struct.unpack(BENCH_PROBE_RESP_FMT, body)
                self.assertEqual((st, rx_len, recv_ns), (serve_cmd.AFD_STATUS_UNAUTHORIZED, 0, 0))

                # Framing remains synchronized after draining tx_bytes
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_PING, b"sync-ok", seq=3)
                self.assertEqual((rop, body), (serve_cmd.AFD_OP_PING, b"sync-ok"))
        finally:
            _close_proc(proc)

    def test_unsafe_no_auth_with_token_still_enforces_hello(self) -> None:
        token = "pr11-token-precedence-secret"
        proc, port = self._spawn_probe_worker(token=token, unsafe_no_auth=True)
        try:
            # 1. Unauthenticated MODEL_INFO before HELLO MUST be rejected with AFD_OP_ERR + closed socket
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_MODEL_INFO, seq=1)
                self.assertEqual(rop, serve_cmd.AFD_OP_ERR)
                self.assertEqual(body, b"")
                _assert_socket_closed(self, s)

            # 2. Unauthenticated BENCH_PROBE before HELLO MUST be rejected with AFD_OP_ERR + closed socket
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                breq = struct.pack(BENCH_PROBE_REQ_FMT, 0, 0, 0, 0)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, breq, seq=1)
                self.assertEqual(rop, serve_cmd.AFD_OP_ERR)
                self.assertEqual(body, b"")
                _assert_socket_closed(self, s)

            # 3. After valid HELLO, MODEL_INFO advertises AUTH_REQUIRED + BENCH_PROBE and probes succeed
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_HELLO, token.encode("utf-8"), seq=1)
                self.assertEqual(rop, serve_cmd.AFD_OP_HELLO)
                self.assertEqual(struct.unpack(HELLO_RESP_FMT, body), (0, 1))

                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_MODEL_INFO, seq=2)
                self.assertEqual(rop, serve_cmd.AFD_OP_MODEL_INFO)
                _hd, _id, _ne, _tk, _tl, _fp4, caps, _wv = struct.unpack(MODEL_INFO_FMT, body)
                self.assertTrue(caps & serve_cmd.AFD_CAP_AUTH_REQUIRED)
                self.assertTrue(caps & serve_cmd.AFD_CAP_BENCH_PROBE)
                self.assertTrue(caps & serve_cmd.AFD_CAP_PROBE_ONLY)

                tx = b"auth-ok!"
                req = struct.pack(BENCH_PROBE_REQ_FMT, 0, len(tx), len(tx), 0) + tx
                _m, rop, _f, body = _rpc(s, serve_cmd.AFD_OP_BENCH_PROBE, req, seq=3)
                st, rx_len, _ns = struct.unpack(BENCH_PROBE_RESP_FMT, body[:16])
                self.assertEqual((rop, st, rx_len, body[16:]), (serve_cmd.AFD_OP_BENCH_PROBE, 0, len(tx), tx))
        finally:
            _close_proc(proc)


if __name__ == "__main__":
    unittest.main()
