#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HybridAFD Dashboard — Universal, Schema-Driven Control Plane & Multi-System Explorer.

Pure Python 3.9+ stdlib server (default http://127.0.0.1:8088).
Serves the 2-tab web dashboard (Live Console + Multi-System Benchmarks) from
`/api/snapshot`, `/api/telemetry`, and `/api/benchmarks`.

Design invariants:
- Zero side effects on import (no threads, sockets, or subprocesses at import time).
- 100% schema-driven: works for any 2-to-N node cluster, model, quant, drafter,
  interconnect, and placement policy (prefix, bitmask/3bit_first, EP2/EP3/asym).
- Lazy-start telemetry: polling starts only when a client calls `/api/telemetry`
  and stops automatically 30 s after the last client disconnects.
- Zero inference impact: dedicated `AFD_OP_HEALTH` TCP socket per Metal worker;
  coordinator `/afd_stats` & `/health` are idle-gated unless `stats_schema >= 2`.
- Recursive mtime-cached benchmark auto-discovery with automatic IPv4 sanitization.
- Fail-closed security: loopback-only by default, mandatory Bearer auth under
  `--allow-lan`, and Host/Origin validation against DNS-rebinding & CSRF.
"""
from __future__ import annotations

import argparse
import collections
import hmac
import ipaddress
import json
import math
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlparse, urlunparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

DASH_ROOT = Path(__file__).resolve().parent
REPO_ROOT = DASH_ROOT.parent
UI_DIR = DASH_ROOT / "ui"

STATIC_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
}

if str(DASH_ROOT) not in sys.path:
    sys.path.insert(0, str(DASH_ROOT))

import card_svg as card_svg_mod  # noqa: E402
import schema as schema_mod  # noqa: E402

AFD_MAGIC = 0x41464431
AFD_OP_HEALTH = 1
AFD_OP_HELLO = 8
AFD_HDR_FMT = "<IHHII"
AFD_HDR_SZ = struct.calcsize(AFD_HDR_FMT)  # 16 bytes
HELLO_RESP_FMT = "<II"
HELLO_RESP_SZ = struct.calcsize(HELLO_RESP_FMT)  # 8 bytes
MAC_HEALTH_FMT = "<8I14Q"
MAC_HEALTH_SZ = struct.calcsize(MAC_HEALTH_FMT)  # 144 bytes
GIB = float(1 << 30)

_probe_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_probe_lock = threading.Lock()


def _run(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return 1, "", str(e)


class _SafeAuthRedirectHandler(HTTPRedirectHandler):
    """Strip Authorization header if a redirect changes host/port/scheme."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            orig_p = urlparse(req.full_url)
            new_p = urlparse(new_req.full_url)
            if (orig_p.scheme, orig_p.netloc) != (new_p.scheme, new_p.netloc):
                new_req.remove_header("Authorization")
                new_req.remove_header("authorization")
        return new_req


_HTTP_OPENER = build_opener(_SafeAuthRedirectHandler())


def _coordinator_headers(accept: str) -> dict[str, str]:
    headers = {"Accept": accept}
    coord_key = (os.environ.get("HYBRIDAFD_COORDINATOR_API_KEY") or os.environ.get("HYBRIDAFD_API_KEY") or "").strip()
    if coord_key and coord_key.isascii() and "\r" not in coord_key and "\n" not in coord_key:
        headers["Authorization"] = f"Bearer {coord_key}"
    return headers


def _http_get_json_status(url: str, timeout: float = 1.0) -> tuple[dict[str, Any] | None, str | None]:
    try:
        req = Request(url, headers=_coordinator_headers("application/json"))
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return (data, None) if isinstance(data, dict) else (None, "invalid json")
            return None, f"HTTP {resp.status}"
    except HTTPError as exc:
        if exc.code == 401:
            return None, "HTTP 401 unauthorized (set HYBRIDAFD_COORDINATOR_API_KEY)"
        if exc.code == 403:
            return None, "HTTP 403 forbidden"
        return None, f"HTTP {exc.code}"
    except (URLError, TimeoutError, ValueError, OSError):
        return None, "unreachable"


def _http_get_json(url: str, timeout: float = 1.0) -> dict[str, Any] | None:
    data, _ = _http_get_json_status(url, timeout=timeout)
    return data


def _http_get_text_status(url: str, timeout: float = 1.0) -> tuple[str | None, str | None]:
    try:
        req = Request(url, headers=_coordinator_headers("text/plain"))
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="replace"), None
            return None, f"HTTP {resp.status}"
    except HTTPError as exc:
        if exc.code == 401:
            return None, "HTTP 401 unauthorized (set HYBRIDAFD_COORDINATOR_API_KEY)"
        return None, f"HTTP {exc.code}"
    except (URLError, TimeoutError, ValueError, OSError):
        return None, "unreachable"


def _http_get_text(url: str, timeout: float = 1.0) -> str | None:
    txt, _ = _http_get_text_status(url, timeout=timeout)
    return txt


def _derive_metrics_url(api_url: str | None) -> str | None:
    if not api_url:
        return None
    try:
        p = urlparse(api_url)
        if not p.scheme or not p.netloc:
            return None
        path = (p.path or "").rstrip("/")
        if path.endswith("/afd_stats"):
            return None
        if path.endswith("/health"):
            new_path = path[: -len("/health")] + "/metrics"
        elif path.endswith("/metrics"):
            new_path = path
        elif not path:
            new_path = "/metrics"
        else:
            new_path = f"{path}/metrics"
        return urlunparse((p.scheme, p.netloc, new_path, "", "", ""))
    except Exception:
        return None


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key live token/request gauges & counters from coordinator /metrics."""
    tf_out: dict[str, float] = {}
    vllm_out: dict[str, float] = {}
    tf_targets = {
        "tensorfold:generation_tokens_total": "gen_total",
        "tensorfold:generation_tokens_running": "gen_running",
        "tensorfold:requests_running": "requests_running",
        "tensorfold:requests_waiting": "requests_waiting",
    }
    vllm_targets = {
        "vllm:generation_tokens_total": "gen_total",
        "vllm:num_requests_running": "requests_running",
        "vllm:num_requests_waiting": "requests_waiting",
    }
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "{" in line:
            brace_end = line.find("}")
            if brace_end < 0:
                continue
            metric_key = line[: line.find("{")].strip()
            rest = line[brace_end + 1 :].strip().split()
            if not rest:
                continue
            val_tok = rest[0]
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            metric_key = parts[0]
            val_tok = parts[1]

        if metric_key in tf_targets:
            bucket, alias = tf_out, tf_targets[metric_key]
        elif metric_key in vllm_targets:
            bucket, alias = vllm_out, vllm_targets[metric_key]
        else:
            continue

        try:
            val = float(val_tok)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        bucket[alias] = bucket.get(alias, 0.0) + val

    return tf_out if tf_out else vllm_out


# =============================================================================
# Binary Metal Worker Health Socket Client (`AFD_OP_HEALTH`)
# =============================================================================
def parse_mac_health_body(body: bytes) -> dict[str, Any]:
    """Decode the 144-byte AFD_OP_HEALTH payload (<8I14Q)."""
    if len(body) != MAC_HEALTH_SZ:
        raise ValueError(f"Expected {MAC_HEALTH_SZ} bytes, got {len(body)}")
    vals = struct.unpack(MAC_HEALTH_FMT, body)
    keys = (
        "status",
        "start_layer",
        "num_layers",
        "max_microbatches",
        "max_decode_rows",
        "max_prefill_rows",
        "simulate_256gb",
        "worker_pid",
        "metal_active_bytes",
        "metal_peak_bytes",
        "metal_limit_bytes",
        "phys_cur_bytes",
        "phys_peak_bytes",
        "phys_limit_bytes",
        "scratch_arena_bytes",
        "reserve_cap_bytes",
        "moe_calls",
        "moe_rows_total",
        "reserve_overflows",
        "max_mid_pass_growth",
        "total_gpu_us",
        "total_wall_us",
    )
    return dict(zip(keys, vals))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r <= 0:
            raise ConnectionError("EOF from Metal worker health socket")
        got += r
    return bytes(buf)


class MetalHealthClient:
    """Dedicated TCP connection for AFD_OP_HELLO + AFD_OP_HEALTH (never shares decode sockets)."""

    def __init__(self, host: str, port: int, token: str | None = None) -> None:
        self.host = host
        self.port = port
        self.token = os.environ.get("HYBRIDAFD_TOKEN", "") if token is None else token
        self._sock: socket.socket | None = None
        self._seq = 0
        self._backoff_s = 1.0
        self._next_try: float | None = None
        self._last_err: str | None = None

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _handshake_hello(self, s: socket.socket) -> None:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        tok_bytes = (self.token or "").encode("utf-8")
        hdr = struct.pack(AFD_HDR_FMT, AFD_MAGIC, AFD_OP_HELLO, 0, self._seq, len(tok_bytes))
        s.sendall(hdr + tok_bytes)
        rh = _recv_exact(s, AFD_HDR_SZ)
        magic, op, _flags, _seq, plen = struct.unpack(AFD_HDR_FMT, rh)
        if magic != AFD_MAGIC or op != AFD_OP_HELLO or plen < HELLO_RESP_SZ or plen > 1024:
            raise ValueError(f"Bad HELLO header: magic={magic:#x} op={op} plen={plen}")
        body = _recv_exact(s, plen)
        status, _wire_ver = struct.unpack(HELLO_RESP_FMT, body[:HELLO_RESP_SZ])
        if status != 0:
            raise PermissionError(f"auth rejected (status={status}; check HYBRIDAFD_TOKEN)")

    def poll(self) -> tuple[dict[str, Any] | None, str | None]:
        now = time.monotonic()
        if self._sock is None:
            if self._next_try is not None and now < self._next_try:
                return None, self._last_err or "backoff"
            s: socket.socket | None = None
            try:
                s = socket.create_connection((self.host, self.port), timeout=0.25)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(0.35)
                self._handshake_hello(s)
                self._sock = s
                self._backoff_s = 1.0
                self._last_err = None
            except Exception as e:
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass
                self._last_err = str(e)
                self._next_try = now + self._backoff_s
                self._backoff_s = min(5.0, self._backoff_s * 1.8)
                return None, self._last_err

        self._seq = (self._seq + 1) & 0xFFFFFFFF
        try:
            req = struct.pack(AFD_HDR_FMT, AFD_MAGIC, AFD_OP_HEALTH, 0, self._seq, 0)
            self._sock.sendall(req)
            hdr = _recv_exact(self._sock, AFD_HDR_SZ)
            magic, op, _flags, _seq, plen = struct.unpack(AFD_HDR_FMT, hdr)
            if magic != AFD_MAGIC or op != AFD_OP_HEALTH or plen != MAC_HEALTH_SZ:
                raise ValueError(f"Bad health header: magic={magic:#x} op={op} plen={plen}")
            self._last_err = None
            return parse_mac_health_body(_recv_exact(self._sock, plen)), None
        except Exception as e:
            self.close()
            self._last_err = str(e)
            self._next_try = now + self._backoff_s
            self._backoff_s = min(5.0, self._backoff_s * 1.8)
            return None, self._last_err


# =============================================================================
# Step Derivation Algebra & Idle Gate (Generic, Offline-Testable)
# =============================================================================
class CoordinatorGate:
    """Idle-gate ensuring zero mid-decode socket contention when stats_schema < 2."""

    def __init__(self, policy: str = "auto") -> None:
        self.policy = policy if policy in ("auto", "guarded", "fast", "off") else "auto"
        self.fast_safe = False
        self.quiet_ticks = 0
        self.last_poll_mono: float | None = None
        self.polls = 0
        self.skipped_busy = 0

    def observe_stats(self, afd_stats: dict[str, Any] | None) -> None:
        if isinstance(afd_stats, dict) and int(afd_stats.get("stats_schema", 1)) >= 2:
            self.fast_safe = True

    @property
    def effective_mode(self) -> str:
        if self.policy == "off":
            return "off"
        if self.policy == "fast" or (self.policy == "auto" and self.fast_safe):
            return "fast"
        return "idle_gated"

    def allow_poll(self, now_mono: float, worker_ok: bool, d_worker_calls: int) -> bool:
        mode = self.effective_mode
        if mode == "off":
            return False
        if mode == "fast":
            self.last_poll_mono = now_mono
            self.polls += 1
            return True
        if not worker_ok:
            if self.last_poll_mono is None or (now_mono - self.last_poll_mono) >= 2.0:
                self.last_poll_mono = now_mono
                self.polls += 1
                return True
            return False
        if d_worker_calls > 0:
            self.quiet_ticks = 0
            self.skipped_busy += 1
            return False
        self.quiet_ticks += 1
        if self.quiet_ticks >= 2 and (self.last_poll_mono is None or (now_mono - self.last_poll_mono) >= 1.0):
            self.last_poll_mono = now_mono
            self.polls += 1
            return True
        return False


def derive_step_metrics(
    prev_stats: dict[str, Any] | None,
    cur_stats: dict[str, Any] | None,
    dt_s: float,
    *,
    remote_layers: int = 20,
    layers: int | None = None,
    K: int | None = None,
    prev_workers_health: dict[str, dict[str, Any]] | None = None,
    cur_workers_health: dict[str, dict[str, Any]] | None = None,
    tok_s: float | None = None,
    tok_src: str | None = None,
    requests_info: dict[str, int] | None = None,
    keephot_window_ms: int = 2000,
    worker_idle_ms: dict[str, float] | None = None,
    burst: bool = False,
    span_ms: float | None = None,
    api_ok: bool = False,
) -> dict[str, Any]:
    """Derive generic per-step breakdown & per-worker telemetry from cumulative counters."""
    if layers is not None and K is not None:
        remote_layers = max(1, int(layers) - int(K))
    dt_s = max(1e-6, float(dt_s))
    span = float(span_ms) if span_ms is not None else dt_s * 1000.0
    reset = False
    clamped = False
    idle_map = worker_idle_ms or {}

    workers_out: dict[str, dict[str, Any]] = {}
    total_d_calls = 0

    # 1. From dedicated binary Metal health sockets
    for wid, cur_m in (cur_workers_health or {}).items():
        if not isinstance(cur_m, dict):
            continue
        prev_m = (prev_workers_health or {}).get(wid)
        if isinstance(prev_m, dict):
            rc = int(cur_m.get("moe_calls", 0)) - int(prev_m.get("moe_calls", 0))
            rr = int(cur_m.get("moe_rows_total", 0)) - int(prev_m.get("moe_rows_total", 0))
            rg = int(cur_m.get("total_gpu_us", 0)) - int(prev_m.get("total_gpu_us", 0))
            rw = int(cur_m.get("total_wall_us", 0)) - int(prev_m.get("total_wall_us", 0))
            if rc < 0 or rr < 0 or rg < 0 or rw < 0:
                clamped = True
            dc, dr, dg, dw = max(0, rc), max(0, rr), max(0, rg), max(0, rw)
        else:
            dc = dr = dg = dw = 0
        total_d_calls += dc
        ims = float(idle_map.get(wid, 0.0))
        keephot = "holding" if dc > 0 else ("armed" if ims < keephot_window_ms else "released")
        workers_out[wid] = {
            "kind": "metal",
            "calls": dc,
            "rows": dr,
            "gpu_us_per_rpc": round(dg / dc, 2) if dc > 0 else None,
            "wall_us_per_rpc": round(dw / dc, 2) if dc > 0 else None,
            "rtt_us_per_rpc": None,
            "rows_per_rpc": round(dr / dc, 3) if dc > 0 else None,
            "mem_active_gib": round(float(cur_m.get("metal_active_bytes", 0)) / GIB, 2),
            "mem_peak_gib": round(float(cur_m.get("metal_peak_bytes", 0)) / GIB, 2),
            "mem_limit_gib": round(float(cur_m.get("metal_limit_bytes", 0)) / GIB, 2),
            "phys_gib": round(float(cur_m.get("phys_cur_bytes", 0)) / GIB, 2),
            "overflows": int(cur_m.get("reserve_overflows", 0)),
            "growth_bytes": int(cur_m.get("max_mid_pass_growth", 0)),
            "idle_ms": round(ims, 1),
            "keephot": keephot,
        }

    # 2. From stats_schema=3 `workers` dict (or AFD3 `spark2`/`mac` dicts)
    if isinstance(cur_stats, dict):
        stats_workers: dict[str, dict[str, Any]] = {}
        if isinstance(cur_stats.get("workers"), dict):
            stats_workers.update(cur_stats["workers"])
        else:
            for k in ("spark2", "mac"):
                if isinstance(cur_stats.get(k), dict):
                    stats_workers[k] = cur_stats[k]
        prev_sw: dict[str, dict[str, Any]] = {}
        if isinstance(prev_stats, dict):
            if isinstance(prev_stats.get("workers"), dict):
                prev_sw.update(prev_stats["workers"])
            else:
                for k in ("spark2", "mac"):
                    if isinstance(prev_stats.get(k), dict):
                        prev_sw[k] = prev_stats[k]

        for wid, cw in stats_workers.items():
            if not isinstance(cw, dict):
                continue
            pw = prev_sw.get(wid) if isinstance(prev_sw.get(wid), dict) else None
            dc = max(0, int(cw.get("calls", 0)) - int(pw.get("calls", 0))) if pw else 0
            dr = max(0, int(cw.get("rows", 0)) - int(pw.get("rows", 0))) if pw else 0
            total_d_calls += dc
            mem_act = cw.get("mem_active_bytes", cw.get("metal_active_bytes", cw.get("cuda_active_bytes", 0)))
            mem_pk = cw.get("mem_peak_bytes", cw.get("metal_peak_bytes", cw.get("cuda_peak_bytes", mem_act)))
            mem_lim = cw.get("mem_limit_bytes", cw.get("metal_limit_bytes", 0))
            base = workers_out.get(wid) or {}
            base.update({
                "kind": cw.get("kind") or ("cuda" if "cuda_active_bytes" in cw else "metal"),
                "calls": base.get("calls") or dc,
                "rows": base.get("rows") or dr,
                "rtt_us_per_rpc": round(float(cw["avg_decode_rtt_us"]), 2) if cw.get("avg_decode_rtt_us") else base.get("rtt_us_per_rpc"),
                "gpu_us_per_rpc": round(float(cw["avg_decode_gpu_us"]), 2) if cw.get("avg_decode_gpu_us") else base.get("gpu_us_per_rpc"),
                "wall_us_per_rpc": round(float(cw["avg_decode_wall_us"]), 2) if cw.get("avg_decode_wall_us") else base.get("wall_us_per_rpc"),
                "mem_active_gib": round(float(mem_act) / GIB, 2) if mem_act else base.get("mem_active_gib"),
                "mem_peak_gib": round(float(mem_pk) / GIB, 2) if mem_pk else base.get("mem_peak_gib"),
                "mem_limit_gib": round(float(mem_lim) / GIB, 2) if mem_lim else base.get("mem_limit_gib"),
                "overflows": int(cw.get("reserve_overflows", base.get("overflows", 0))),
                "growth_bytes": int(cw.get("max_mid_pass_growth", base.get("growth_bytes", 0))),
            })
            workers_out[wid] = base

    # 3. Coordinator step anatomy from cumulative counters (schema 2 or schema 3)
    step_block: dict[str, Any] | None = None
    d_prefill_calls = 0
    if isinstance(cur_stats, dict) and isinstance(prev_stats, dict):
        d_wc_raw = int(cur_stats.get("window_calls", 0)) - int(prev_stats.get("window_calls", 0))
        tx_key = "wire_bytes_tx" if "wire_bytes_tx" in cur_stats else "tx_bytes"
        rx_key = "wire_bytes_rx" if "wire_bytes_rx" in cur_stats else "rx_bytes"
        d_tx_raw = int(cur_stats.get(tx_key, 0)) - int(prev_stats.get(tx_key, 0))
        if d_wc_raw < 0 or d_tx_raw < 0:
            reset = True
        else:
            def _pos_delta(*keys: str) -> int:
                nonlocal clamped
                for k in keys:
                    if k in cur_stats:
                        dv = int(cur_stats.get(k, 0)) - int(prev_stats.get(k, 0))
                        if dv < 0:
                            clamped = True
                            return 0
                        return dv
                return 0

            wc = d_wc_raw
            d_wrows = _pos_delta("window_rows", "rpc_rows")
            d_pp = _pos_delta("pingpong_calls")
            d_prefill_calls = _pos_delta("prefill_calls", "prefill_rpc_calls")
            d_tx = d_tx_raw
            d_rx = _pos_delta(rx_key)

            prefill_obj = None
            if d_prefill_calls > 0:
                prefill_obj = {
                    "calls": d_prefill_calls,
                    "lower_ms": round(_pos_delta("us_prefill_lower") / 1000.0 / d_prefill_calls, 2),
                    "upper_coord_ms": round(_pos_delta("us_prefill_upper_coord", "us_prefill_upper_rtx") / 1000.0 / d_prefill_calls, 2),
                    "worker_rpc_ms": round(_pos_delta("us_prefill_worker_rpc", "us_prefill_mac_rpc") / 1000.0 / d_prefill_calls, 2),
                }

            if wc > 0:
                ms_engram = _pos_delta("us_engram") / 1000.0 / wc
                ms_lower = _pos_delta("us_lower", "us_l0_to_k") / 1000.0 / wc
                ms_upper = _pos_delta("us_upper_total") / 1000.0 / wc
                ms_coord_up = _pos_delta("us_coord_upper_only", "us_rtx_upper_only") / 1000.0 / wc
                ms_worker_gpu = _pos_delta("us_worker_gpu", "us_mac_gpu") / 1000.0 / wc
                ms_worker_wall = _pos_delta("us_worker_wall", "us_mac_wall") / 1000.0 / wc
                ms_wire_rtt = _pos_delta("us_wire_rtt") / 1000.0 / wc
                ms_lm = _pos_delta("us_lm_head") / 1000.0 / wc
                ms_drafter = _pos_delta("us_drafter", "us_dspark") / 1000.0 / wc

                ms_wall = ms_lower + ms_upper + ms_lm + ms_drafter
                ms_exposed = max(0.0, ms_upper - ms_coord_up)
                ms_wire_only = max(0.0, ms_wire_rtt - ms_worker_wall)
                ms_worker_ovh = max(0.0, ms_worker_wall - ms_worker_gpu)
                ms_hidden = max(0.0, ms_wire_rtt - ms_exposed)
                ms_work = ms_lower + ms_coord_up + ms_wire_only + ms_worker_ovh + ms_worker_gpu + ms_lm + ms_drafter

                hidden_ratio = (ms_hidden / ms_wire_rtt) if ms_wire_rtt > 0 else 0.0
                overlap = (ms_wire_rtt / ms_upper) if ms_upper > 0 else 0.0
                rows_per_win = d_wrows / wc
                pp_ratio = d_pp / wc
                rpcs_per_win = max(1e-6, max(1, remote_layers) * (1.0 + pp_ratio))
                bound_coord = ((ms_lower + ms_coord_up + ms_lm + ms_drafter) / ms_wall) if ms_wall > 0 else 0.0

                span_s = max(1e-6, span / 1000.0)
                tx_gbps = (d_tx * 8.0) / span_s / 1e9
                rx_gbps = (d_rx * 8.0) / span_s / 1e9
                wire_only_total_s = max(0.0, (ms_wire_only * wc) / 1000.0)
                flight_gbps_dir = ((d_tx + d_rx) * 8.0 / wire_only_total_s / 1e9 / 2.0) if wire_only_total_s > 1e-9 else 0.0
                kib_per_win = (d_tx + d_rx) / wc / 1024.0
                toks_per_win = (tok_s * span_s / wc) if (tok_s is not None and tok_src in ("health_live", "metrics_delta")) else None

                step_block = {
                    "burst": bool(burst),
                    "span_ms": round(span, 1),
                    "windows": wc,
                    "rows_per_window": round(rows_per_win, 3),
                    "pp_ratio": round(pp_ratio, 4),
                    "rpcs_per_window": round(rpcs_per_win, 3),
                    "ms": {
                        "engram": round(ms_engram, 3),
                        "l0_to_k": round(ms_lower, 3),
                        "upper_total": round(ms_upper, 3),
                        "coord_upper_only": round(ms_coord_up, 3),
                        "worker_gpu": round(ms_worker_gpu, 3),
                        "worker_wall": round(ms_worker_wall, 3),
                        "wire_rtt": round(ms_wire_rtt, 3),
                        "lm_head": round(ms_lm, 3),
                        "drafter": round(ms_drafter, 3),
                        "wall": round(ms_wall, 3),
                        "work": round(ms_work, 3),
                        "exposed_wait": round(ms_exposed, 3),
                        "hidden": round(ms_hidden, 3),
                        "wire_only": round(ms_wire_only, 3),
                        "worker_overhead": round(ms_worker_ovh, 3),
                    },
                    "hidden_ratio": round(hidden_ratio, 4),
                    "overlap": round(overlap, 3),
                    "bound_coord": round(bound_coord, 4),
                    "toks_per_window": round(toks_per_win, 3) if toks_per_win is not None else None,
                    "wire": {
                        "tx_gbps": round(tx_gbps, 4),
                        "rx_gbps": round(rx_gbps, 4),
                        "flight_gbps_dir": round(flight_gbps_dir, 3),
                        "kib_per_window": round(kib_per_win, 2),
                    },
                    "prefill": prefill_obj,
                }
            elif prefill_obj is not None:
                span_s = max(1e-6, span / 1000.0)
                step_block = {
                    "burst": bool(burst),
                    "span_ms": round(span, 1),
                    "windows": 0,
                    "rows_per_window": 0.0,
                    "pp_ratio": 0.0,
                    "rpcs_per_window": 0.0,
                    "ms": None,
                    "hidden_ratio": None,
                    "overlap": None,
                    "bound_coord": None,
                    "toks_per_window": None,
                    "wire": {
                        "tx_gbps": round((d_tx * 8.0) / span_s / 1e9, 4),
                        "rx_gbps": round((d_rx * 8.0) / span_s / 1e9, 4),
                        "flight_gbps_dir": 0.0,
                        "kib_per_window": 0.0,
                    },
                    "prefill": prefill_obj,
                }

    if not workers_out and cur_stats is None and not api_ok and tok_s is None:
        state = "offline"
    elif step_block is not None and step_block["windows"] > 0:
        state = "active"
    elif d_prefill_calls > 0:
        state = "prefill"
    elif total_d_calls > 0 or (tok_s is not None and tok_s > 0.1):
        state = "active"
    else:
        state = "idle"

    return {
        "state": state,
        "reset": reset,
        "clamped": clamped,
        "tok_s": round(tok_s, 2) if tok_s is not None else None,
        "tok_src": tok_src,
        "requests": requests_info,
        "workers": workers_out,
        "step": step_block,
    }


# =============================================================================
# Dynamic Node Hardware Probing (Local Mac, SSH-Remote Mac, SSH-Remote CUDA)
# =============================================================================
def _parse_mac_probe_output(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data["bw_gb_s"] = schema_mod.chip_mem_bw_gb_s(data.get("device"))
            return data
    except Exception:
        pass
    return {"reachable": False}


_MAC_PROBE_PY = r"""
import json, platform, re, subprocess
def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        return p.returncode, p.stdout.strip()
    except Exception:
        return 1, ""

mem_bytes = 0
rc, out = run(["sysctl", "-n", "hw.memsize"])
if rc == 0 and out.isdigit(): mem_bytes = int(out)
wired_limit_mb = 0
rc, out = run(["sysctl", "-n", "iogpu.wired_limit_mb"])
if rc == 0 and out.isdigit(): wired_limit_mb = int(out)
swap_mb = 0.0
rc, out = run(["sysctl", "-n", "vm.swapusage"])
if rc == 0:
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if m:
        v = float(m.group(1))
        swap_mb = round(v * 1024.0 if m.group(2) == "G" else v, 2)
vm = {"wired_gib": 0.0, "free_gib": 0.0, "active_gib": 0.0, "compressed_gib": 0.0}
rc, out = run(["vm_stat"])
if rc == 0:
    psm = re.search(r"page size of (\d+) bytes", out)
    ps = int(psm.group(1)) if psm else 16384
    def pg(lbl):
        mm = re.search(rf"{re.escape(lbl)}:\s+(\d+)\.", out)
        return int(mm.group(1)) if mm else 0
    gib = 1024 ** 3
    vm = {
        "wired_gib": round(pg("Pages wired down") * ps / gib, 2),
        "free_gib": round((pg("Pages free") + pg("Pages speculative")) * ps / gib, 2),
        "active_gib": round(pg("Pages active") * ps / gib, 2),
        "compressed_gib": round(pg("Pages occupied by compressor") * ps / gib, 2),
    }
chip = platform.processor()
rc, out = run(["sysctl", "-n", "machdep.cpu.brand_string"])
if rc == 0 and out: chip = out
tot_gib = round(mem_bytes / (1024 ** 3), 1)
lim_gib = round(wired_limit_mb / 1024.0, 1) if wired_limit_mb > 0 else round(tot_gib * 0.75, 1)
print(json.dumps({
    "reachable": True, "kind": "metal", "device": chip,
    "mem_total_gib": tot_gib, "mem_limit_gib": lim_gib,
    "wired_limit_mb": wired_limit_mb, "swap_used_mb": swap_mb, "vm": vm,
}))
"""

_CUDA_PROBE_PY = r"""
import json, subprocess
def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=4)
        return p.returncode, p.stdout.strip()
    except Exception:
        return 1, ""

gpus = []
rc, out = run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit", "--format=csv,noheader,nounits"])
if rc == 0:
    for line in out.splitlines():
        c = [x.strip() for x in line.split(",")]
        if len(c) >= 8:
            try:
                gpus.append({
                    "index": int(c[0]), "name": c[1],
                    "vram_used_gib": round(float(c[2]) / 1024.0, 2),
                    "vram_total_gib": round(float(c[3]) / 1024.0, 2),
                    "util": float(c[4]), "temp_c": float(c[5]),
                    "power_w": float(c[6]), "power_limit_w": float(c[7]),
                })
            except ValueError:
                pass
mem = {}
try:
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                mem[k] = round(int(v.strip().split()[0]) / (1024 * 1024), 2)
except Exception:
    pass
dev = gpus[0]["name"] if gpus else "CUDA Node"
tot = round(sum(g["vram_total_gib"] for g in gpus), 2) if gpus else mem.get("MemTotal")
print(json.dumps({"reachable": True, "kind": "cuda", "device": dev, "mem_total_gib": tot, "gpus": gpus, "mem": mem}))
"""


def probe_node(node: dict[str, Any], allow_ssh: bool = True, force: bool = False) -> dict[str, Any]:
    """Probe a single node (local Mac, SSH-remote Mac, or SSH-remote CUDA) with 6s caching."""
    nid = str(node.get("id") or "node")
    now = time.time()
    with _probe_lock:
        cached = _probe_cache.get(nid)
        if not force and cached is not None and (now - cached[0]) < 6.0:
            return cached[1]

    kind = str(node.get("kind") or "metal")
    ssh_host = node.get("ssh_host")
    res: dict[str, Any] = {"reachable": False, "kind": kind}

    if kind == "metal" and not ssh_host and platform.system() == "Darwin":
        rc, out, _ = _run([sys.executable, "-c", _MAC_PROBE_PY], timeout=4.0)
        if rc == 0 and out:
            res = _parse_mac_probe_output(out)
    elif ssh_host and allow_ssh:
        script = _MAC_PROBE_PY if kind == "metal" else _CUDA_PROBE_PY
        try:
            p = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", str(ssh_host), "python3", "-"],
                input=script,
                capture_output=True,
                text=True,
                timeout=7.0,
            )
            if p.returncode == 0 and p.stdout.strip():
                res = _parse_mac_probe_output(p.stdout.strip())
            else:
                res = {"reachable": False, "kind": kind, "error": p.stderr.strip() or "SSH probe failed"}
        except Exception as e:
            res = {"reachable": False, "kind": kind, "error": str(e)}

    with _probe_lock:
        _probe_cache[nid] = (now, res)
    return res


def probe_local_swap_mb() -> float | None:
    if platform.system() != "Darwin":
        return None
    rc, out, _ = _run(["sysctl", "-n", "vm.swapusage"], timeout=1.0)
    if rc == 0:
        m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
        if m:
            v = float(m.group(1))
            return round(v * 1024.0 if m.group(2) == "G" else v, 2)
    return None


# =============================================================================
# Recursive Auto-Discovery Benchmark Catalog (Live mtime Cache)
# =============================================================================
class BenchmarkCatalog:
    """Recursively scans configured receipt directories with mtime caching."""

    def __init__(self, roots: list[Path]) -> None:
        self.roots = [Path(r) for r in roots]
        self._lock = threading.Lock()
        self._cache: dict[Path, tuple[float, int, list[dict[str, Any]], str | None]] = {}

    def _scan_files(self) -> list[tuple[Path, Path]]:
        found: list[tuple[Path, Path]] = []
        seen: set[Path] = set()
        for root in self.roots:
            if not root.exists():
                continue
            if root.is_file() and root.suffix == ".json":
                rp = root.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append((rp, root.parent))
                continue
            for p in sorted(root.rglob("*.json")):
                # Never descend into hidden or private runtime directories
                if any(part.startswith(".") for part in p.relative_to(root).parts):
                    continue
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append((rp, root))
        return found

    def load(self, force: bool = False) -> dict[str, Any]:
        files = self._scan_files()
        runs: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        active_paths = {p for p, _ in files}

        bundled_root = (REPO_ROOT / "benchmarks" / "receipts").resolve()
        with self._lock:
            if force:
                self._cache.clear()
            else:
                for stale in list(self._cache):
                    if stale not in active_paths:
                        self._cache.pop(stale, None)

            for path, root in files:
                try:
                    st = path.stat()
                except OSError:
                    continue
                cached = self._cache.get(path)
                if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
                    r_list, err = cached[2], cached[3]
                else:
                    try:
                        r_list, err = schema_mod.normalize_receipt_file(path, base_root=root)
                    except Exception as exc:
                        r_list, err = [], f"Normalization error: {exc}"
                    try:
                        in_bundled = os.path.commonpath([str(bundled_root), str(path.resolve())]) == str(bundled_root)
                    except ValueError:
                        in_bundled = False
                    for item in r_list:
                        tags = set(item.get("tags") or [])
                        is_local = (not in_bundled) or ("local-bench" in tags)
                        item.setdefault("source", {})["origin"] = "local" if is_local else "bundled"
                    self._cache[path] = (st.st_mtime, st.st_size, r_list, err)
                if r_list:
                    runs.extend(r_list)
                elif err:
                    skipped.append({"file": path.name, "reason": err})

        # Ensure unique IDs across all discovered runs
        seen_ids: dict[str, int] = {}
        final_runs: list[dict[str, Any]] = []
        for r in runs:
            rc = json.loads(json.dumps(r))
            rid = rc["id"]
            if rid in seen_ids:
                seen_ids[rid] += 1
                rc["id"] = f"{rid}-{seen_ids[rid]}"
            else:
                seen_ids[rid] = 1
            final_runs.append(rc)

        pairs = schema_mod.enrich_runs_and_pairs(final_runs)
        coalesced_runs = schema_mod.coalesce_sibling_runs(final_runs)

        # Build dynamic filter facets strictly from discovered runs
        models = sorted({((r.get("topology") or {}).get("model") or {}).get("name", "") for r in final_runs} - {""})
        rigs = sorted({(r.get("rig") or {}).get("short_name", "") for r in final_runs} - {""})
        quants = sorted({((r.get("topology") or {}).get("model") or {}).get("quant", "") for r in final_runs} - {""})
        drafters = sorted({((r.get("config") or {}).get("drafter_name") or "None") for r in final_runs})
        policies = sorted({(r.get("config") or {}).get("split_policy", "") for r in final_runs} - {""})
        interconnects = sorted({ic for r in final_runs for ic in ((r.get("rig") or {}).get("interconnects") or [])})

        return {
            "schema": "hybridafd.benchmarks_catalog.v2",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "run_count": len(final_runs),
            "roots": [str(r) for r in self.roots if r.exists()],
            "facets": {
                "models": models,
                "rigs": rigs,
                "quants": quants,
                "drafters": drafters,
                "split_policies": policies,
                "interconnects": interconnects,
            },
            "pairs": pairs,
            "runs": final_runs,
            "coalesced_runs": coalesced_runs,
            "skipped": skipped,
        }


# =============================================================================
# Live Telemetry Hub (Lazy-Start, Multi-Node, Auto-Stop After 30s Idle)
# =============================================================================
class TelemetryHub:
    """Generic multi-node live telemetry hub shared by Web UI and TUI."""

    def __init__(
        self,
        cluster_cfg: dict[str, Any],
        allow_ssh: bool = False,
        telemetry_fixture: dict[str, Any] | None = None,
    ) -> None:
        self._cfg = cluster_cfg
        self._allow_ssh = allow_ssh
        self._fixture = schema_mod.sanitize_ips(telemetry_fixture) if isinstance(telemetry_fixture, dict) else None
        self._lock = threading.Lock()
        self._ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=2400)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_client_mono: float | None = None
        self._seq = 0
        self._epoch = 1
        self._topo_ver = 1
        self._topo_sig: str | None = None
        self._gate = CoordinatorGate(os.environ.get("HYBRIDAFD_DASH_COORD_POLL", "auto"))
        self._last_stats: dict[str, Any] | None = None
        self._last_health: dict[str, Any] | None = None
        self._last_workers_health: dict[str, dict[str, Any]] = {}
        self._last_topology: dict[str, Any] | None = None
        self._last_node_probes: dict[str, dict[str, Any]] = {}
        self._last_swap_mb: float | None = None
        self._last_host_mono: float | None = None
        self._last_coord_ok = False
        self._last_coord_err: str | None = None
        self._last_coord_mono: float | None = None
        self._last_api_ok = False
        self._last_api_err: str | None = None
        self._last_api_mono: float | None = None
        self._last_worker_ok: dict[str, bool] = {}
        self._last_worker_err: dict[str, str | None] = {}
        self._last_worker_mono: dict[str, float] = {}
        try:
            raw_ms = int(os.environ.get("HYBRIDAFD_DASH_TELEMETRY_MS", "250"))
        except ValueError:
            raw_ms = 250
        self._interval_ms = max(100, min(2000, raw_ms))

    def _coordinator_urls(self) -> tuple[str | None, str | None, str | None]:
        coord = self._cfg.get("coordinator") or {}
        api_url = coord.get("api_url")
        stats_url = coord.get("stats_url")
        metrics_url = coord.get("metrics_url")
        for n in (self._cfg.get("nodes") or []):
            if n.get("role") == "coordinator":
                api_url = api_url or n.get("api_url")
                stats_url = stats_url or n.get("stats_url")
                metrics_url = metrics_url or n.get("metrics_url")
        if not metrics_url and api_url:
            metrics_url = _derive_metrics_url(api_url)
        return api_url, stats_url, metrics_url

    def _worker_health_targets(self) -> list[tuple[str, str, int]]:
        targets: list[tuple[str, str, int]] = []
        for n in (self._cfg.get("nodes") or []):
            ht = n.get("health_tcp")
            if isinstance(ht, str) and ":" in ht:
                h, p = ht.rsplit(":", 1)
                if p.isdigit():
                    targets.append((str(n["id"]), h, int(p)))
        for wid, spec in (self._cfg.get("worker_health_tcp") or {}).items():
            if isinstance(spec, str) and ":" in spec:
                h, p = spec.rsplit(":", 1)
                if p.isdigit():
                    targets.append((str(wid), h, int(p)))
        return targets

    def _is_local_mac_worker(self) -> bool:
        if platform.system() != "Darwin":
            return False
        for n in (self._cfg.get("nodes") or []):
            if n.get("kind") == "metal":
                if n.get("ssh_host"):
                    continue
                ht = n.get("health_tcp")
                if isinstance(ht, str) and ":" in ht:
                    h, _ = ht.rsplit(":", 1)
                    if not _is_loopback_host(h):
                        continue
                return True
        targets = self._worker_health_targets()
        if targets:
            return any(_is_loopback_host(h) for _, h, _ in targets)
        return False

    def _update_topology(
        self,
        afd: dict[str, Any] | None,
        hlth: dict[str, Any] | None,
        node_probes: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        topo = schema_mod.adapt_live_stats_to_topology(afd, hlth, self._cfg, node_probes=node_probes)
        sig = json.dumps(
            {
                "m": (topo.get("model") or {}).get("id"),
                "db": ((topo.get("model") or {}).get("drafter") or {}).get("block"),
                "p": (topo.get("placement") or {}).get("spec"),
                "n": [(n.get("id"), n.get("label"), n.get("mem_total_gib"), n.get("mem_limit_gib"), n.get("gpus")) for n in (topo.get("nodes") or [])],
                "l": [(lk.get("from"), lk.get("to"), lk.get("transport"), lk.get("link_gbps")) for lk in (topo.get("links") or [])],
            },
            sort_keys=True,
        )
        with self._lock:
            self._last_topology = topo
            if self._topo_sig is not None and sig != self._topo_sig:
                self._topo_ver += 1
            self._topo_sig = sig
        return topo

    def ensure_running(self) -> None:
        if self._fixture is not None:
            return
        with self._lock:
            self._last_client_mono = time.monotonic()
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run_loop, name="hybridafd-telemetry", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _poll_once_sync(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if self._fixture is not None:
            return None, None
        api_url, stats_url, _metrics_url = self._coordinator_urls()
        afd, coord_err = _http_get_json_status(stats_url, timeout=0.6) if stats_url else (None, "not configured")
        if api_url and api_url == stats_url:
            hlth, api_err = afd, coord_err
        else:
            hlth, api_err = _http_get_json_status(api_url, timeout=0.6) if api_url else (None, "not configured")
        if afd is not None:
            self._gate.observe_stats(afd)
        now_m = time.monotonic()
        with self._lock:
            if afd is not None:
                self._last_stats = afd
                self._last_coord_ok = True
                self._last_coord_err = None
                self._last_coord_mono = now_m
            else:
                self._last_coord_ok = False
                self._last_coord_err = coord_err
                if self._last_coord_mono is None or (now_m - self._last_coord_mono) > 5.0:
                    self._last_stats = None
            if hlth is not None:
                self._last_health = hlth
                self._last_api_ok = True
                self._last_api_err = None
                self._last_api_mono = now_m
            else:
                self._last_api_ok = False
                self._last_api_err = api_err
                if self._last_api_mono is None or (now_m - self._last_api_mono) > 5.0:
                    self._last_health = None
        return afd, hlth

    def build_snapshot(self, force: bool = False) -> dict[str, Any]:
        if self._fixture is not None:
            snap_in = self._fixture.get("snapshot")
            if isinstance(snap_in, dict):
                snap = json.loads(json.dumps(snap_in))
                snap.setdefault("schema", "hybridafd.snapshot.v3")
                snap.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
                if isinstance(snap.get("topology"), dict):
                    snap["topology"] = schema_mod.normalize_topology(snap["topology"])
                return schema_mod.sanitize_ips(snap)
        now_m = time.monotonic()
        with self._lock:
            thread_alive = self._thread is not None and self._thread.is_alive()
            coord_stale = (not self._last_coord_ok) and (self._last_coord_mono is None or (now_m - self._last_coord_mono) > 5.0)
            api_stale = (not self._last_api_ok) and (self._last_api_mono is None or (now_m - self._last_api_mono) > 5.0)
            afd = None if coord_stale else self._last_stats
            hlth = None if api_stale else self._last_health
            workers_h = {wid: wh for wid, wh in self._last_workers_health.items() if self._last_worker_ok.get(wid)}

        if force or not thread_alive:
            afd, hlth = self._poll_once_sync()

        node_probes: dict[str, dict[str, Any]] = {}
        for n in (self._cfg.get("nodes") or []):
            ht = n.get("health_tcp")
            remote_ht = isinstance(ht, str) and ":" in ht and not _is_loopback_host(ht.rsplit(":", 1)[0])
            if n.get("kind") == "metal" and remote_ht and not n.get("ssh_host"):
                continue
            node_probes[str(n["id"])] = probe_node(n, allow_ssh=self._allow_ssh, force=force)
        if not node_probes and self._is_local_mac_worker():
            node_probes["mac"] = probe_node({"id": "mac", "kind": "metal"}, allow_ssh=False, force=force)
        with self._lock:
            self._last_node_probes = dict(node_probes)

        topo = self._update_topology(afd, hlth, node_probes=node_probes)

        # Attach live status per node
        node_status: dict[str, Any] = {}
        for n in topo["nodes"]:
            nid = n["id"]
            pr = node_probes.get(nid) or {}
            wh = workers_h.get(nid) or {}
            used_gib = None
            peak_gib = None
            if n.get("role") == "coordinator":
                if isinstance(afd, dict) and afd.get("gpu_vram_used_bytes"):
                    u_arr = afd["gpu_vram_used_bytes"]
                    t_arr = afd.get("gpu_vram_total_bytes") or []
                    active_u = [
                        float(u_arr[i])
                        for i in range(len(u_arr))
                        if float(u_arr[i]) > 0 or (i < len(t_arr) and float(t_arr[i]) > 0)
                    ]
                    if active_u:
                        used_gib = round(sum(active_u) / GIB, 2)
                elif isinstance(hlth, dict) and (hlth.get("memory") or {}).get("active"):
                    used_gib = round(float(hlth["memory"]["active"]) / GIB, 2)
                if isinstance(afd, dict) and afd.get("gpu_vram_peak_bytes"):
                    p_arr = afd["gpu_vram_peak_bytes"]
                    t_arr = afd.get("gpu_vram_total_bytes") or []
                    active_p = [
                        float(p_arr[i])
                        for i in range(len(p_arr))
                        if float(p_arr[i]) > 0 or (i < len(t_arr) and float(t_arr[i]) > 0)
                    ]
                    if active_p:
                        peak_gib = round(sum(active_p) / GIB, 2)
                elif isinstance(hlth, dict) and (hlth.get("memory") or {}).get("peak"):
                    peak_gib = round(float(hlth["memory"]["peak"]) / GIB, 2)
            else:
                sw = ((afd or {}).get("workers") or {}).get(nid) or (afd or {}).get(nid) or {}
                if isinstance(sw, dict):
                    act = sw.get("mem_active_bytes", sw.get("metal_active_bytes", sw.get("cuda_active_bytes")))
                    pk = sw.get("mem_peak_bytes", sw.get("metal_peak_bytes", sw.get("cuda_peak_bytes", act)))
                    if act:
                        used_gib = round(float(act) / GIB, 2)
                    if pk:
                        peak_gib = round(float(pk) / GIB, 2)
                if used_gib is None and wh.get("metal_active_bytes"):
                    used_gib = round(float(wh["metal_active_bytes"]) / GIB, 2)
                if peak_gib is None and wh.get("metal_peak_bytes"):
                    peak_gib = round(float(wh["metal_peak_bytes"]) / GIB, 2)
                if used_gib is None and isinstance(afd, dict) and n.get("kind") == "metal" and afd.get("mac_metal_active_bytes"):
                    used_gib = round(float(afd["mac_metal_active_bytes"]) / GIB, 2)
                if used_gib is None and (pr.get("vm") or {}).get("wired_gib"):
                    used_gib = pr["vm"]["wired_gib"]

            if n.get("role") == "coordinator":
                reachable = bool(self._last_coord_ok or self._last_api_ok or pr.get("reachable"))
            else:
                reachable = bool(self._last_worker_ok.get(nid) or pr.get("reachable") or (self._last_coord_ok and used_gib is not None))

            node_status[nid] = {
                "reachable": reachable,
                "used_gib": used_gib,
                "peak_gib": peak_gib,
                "gpus": pr.get("gpus") or [],
                "swap_used_mb": pr.get("swap_used_mb"),
                "vm": pr.get("vm"),
            }

        snap = {
            "schema": "hybridafd.snapshot.v3",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "topo_ver": self._topo_ver,
            "topology": topo,
            "node_status": node_status,
            "limits": {
                "cuda_vram_safety_margin_gib": 2.0,
                "metal_os_wired_guard_gib": 16.0,
                "keephot_window_ms": 2000,
            },
            "engine": {
                "reachable": bool(self._last_coord_ok or self._last_api_ok),
                "stats_schema": int(afd.get("stats_schema", 0)) if isinstance(afd, dict) else 0,
                "caps": {"fast_safe": self._gate.fast_safe},
                "max_slots": int((afd or {}).get("max_slots") or (hlth or {}).get("max_batch_size") or 16),
                "max_context": int((afd or {}).get("max_context") or 131072),
                "pingpong": int((afd or {}).get("pingpong", 1 if (afd or {}).get("pingpong_enabled") else 0)),
                "health": hlth,
                "afd_stats": afd,
            },
        }
        return schema_mod.sanitize_ips(snap)

    def _run_loop(self) -> None:
        api_url, stats_url, metrics_url = self._coordinator_urls()
        worker_token = os.environ.get("HYBRIDAFD_TOKEN", "")
        clients = {wid: MetalHealthClient(h, p, token=worker_token) for wid, h, p in self._worker_health_targets()}
        is_local_mac = self._is_local_mac_worker()
        prev_workers: dict[str, dict[str, Any]] = {}
        prev_stats: dict[str, Any] | None = None
        prev_stats_mono: float | None = None
        prev_metrics_cum: float | None = None
        prev_metrics_total: float | None = None
        prev_metrics_mono: float | None = None
        last_metrics_attempt_mono: float | None = None
        consec_metrics_dips = 0
        held_metrics_tok_s: float | None = None
        held_metrics_reqs: dict[str, int] | None = None
        held_metrics_mono: float | None = None
        held_health_tok_s: float | None = None
        held_health_reqs: dict[str, int] | None = None
        held_health_mono: float | None = None
        last_active_worker: dict[str, float] = {}
        prev_tick_mono = time.monotonic()

        try:
            while not self._stop.is_set():
                now_mono = time.monotonic()
                if self._last_client_mono is not None and (now_mono - self._last_client_mono) > 30.0:
                    break
                dt_s = max(0.05, now_mono - prev_tick_mono)
                prev_tick_mono = now_mono

                try:
                    # 1. Poll all dedicated Metal worker health sockets
                    cur_workers: dict[str, dict[str, Any]] = {}
                    d_worker_calls = 0
                    any_worker_ok = False
                    idle_map: dict[str, float] = {}
                    for wid, cli in clients.items():
                        cm, err = cli.poll()
                        ok = cm is not None
                        self._last_worker_ok[wid] = ok
                        self._last_worker_err[wid] = err
                        if ok and cm is not None:
                            any_worker_ok = True
                            self._last_worker_mono[wid] = now_mono
                            cur_workers[wid] = cm
                            pm = prev_workers.get(wid)
                            dc = max(0, int(cm["moe_calls"]) - int(pm["moe_calls"])) if pm else 0
                            d_worker_calls += dc
                            if dc > 0:
                                last_active_worker[wid] = now_mono
                            idle_map[wid] = 0.0 if dc > 0 else ((now_mono - last_active_worker[wid]) * 1000.0 if wid in last_active_worker else 60000.0)

                    # 2. Local Mac swap check (1 Hz, ONLY when Dashboard runs on the Mac worker host)
                    if is_local_mac and (self._last_host_mono is None or (now_mono - self._last_host_mono) >= 1.0):
                        self._last_swap_mb = probe_local_swap_mb()
                        self._last_host_mono = now_mono

                    # 3. Idle-gated coordinator /afd_stats + /health + 1 Hz /metrics
                    cur_stats: dict[str, Any] | None = None
                    tok_s: float | None = None
                    tok_src: str | None = None
                    reqs: dict[str, int] | None = None
                    burst = False
                    span_ms = dt_s * 1000.0

                    if (stats_url or api_url or metrics_url) and self._gate.allow_poll(now_mono, any_worker_ok, d_worker_calls):
                        afd, coord_err = _http_get_json_status(stats_url, timeout=0.6) if stats_url else (None, "not configured")
                        if api_url and api_url == stats_url:
                            hlth, api_err = afd, coord_err
                        else:
                            hlth, api_err = _http_get_json_status(api_url, timeout=0.6) if api_url else (None, "not configured")

                        if afd is not None:
                            self._gate.observe_stats(afd)
                            cur_stats = afd
                            if prev_stats_mono is not None:
                                span_ms = (now_mono - prev_stats_mono) * 1000.0
                                burst = self._gate.effective_mode == "idle_gated" and span_ms > (self._interval_ms * 1.8)
                            prev_stats_mono = now_mono
                            self._last_coord_ok = True
                            self._last_coord_err = None
                            self._last_coord_mono = now_mono
                        else:
                            self._last_coord_ok = False
                            self._last_coord_err = coord_err or ("unreachable" if stats_url else "not configured")

                        if hlth is not None:
                            self._last_api_ok = True
                            self._last_api_err = None
                            self._last_api_mono = now_mono
                            live_blk = hlth.get("live")
                            if isinstance(live_blk, dict):
                                if "decode_tokens_per_second" in live_blk:
                                    tok_s = float(live_blk["decode_tokens_per_second"])
                                    tok_src = "health_live"
                                    held_health_tok_s = tok_s
                                    held_health_mono = now_mono
                                conns = int(live_blk.get("connections", 0))
                                wait = int(live_blk.get("waiting", 0))
                                reqs = {"running": max(0, conns - wait), "waiting": wait}
                                held_health_reqs = dict(reqs)
                        else:
                            self._last_api_ok = False
                            self._last_api_err = api_err or ("unreachable" if api_url else "not configured")

                        with self._lock:
                            if afd is not None:
                                self._last_stats = afd
                            elif self._last_coord_mono is None or (now_mono - self._last_coord_mono) > 5.0:
                                self._last_stats = None
                            if hlth is not None:
                                self._last_health = hlth
                            elif not self._last_api_ok and (self._last_api_mono is None or (now_mono - self._last_api_mono) > 5.0):
                                self._last_health = None

                    # 1 Hz Prometheus /metrics scrape (independent of idle-gate so off-host API-only stays live;
                    # rate-limited on both success and failure so 404s never spam)
                    if tok_s is None and metrics_url and (held_health_mono is None or (now_mono - held_health_mono) > 2.5):
                        if last_metrics_attempt_mono is None or (now_mono - last_metrics_attempt_mono) >= 1.0:
                            last_metrics_attempt_mono = now_mono
                            mtext, merr = _http_get_text_status(metrics_url, timeout=0.6)
                            if mtext is not None:
                                self._last_api_ok = True
                                self._last_api_err = None
                                self._last_api_mono = now_mono
                                mp = _parse_prometheus_metrics(mtext)
                                if "requests_running" in mp or "requests_waiting" in mp:
                                    held_metrics_reqs = {
                                        "running": max(0, int(round(mp.get("requests_running", 0.0)))),
                                        "waiting": max(0, int(round(mp.get("requests_waiting", 0.0)))),
                                    }
                                if "gen_total" in mp or "gen_running" in mp:
                                    gen_total = mp.get("gen_total", 0.0)
                                    cum_gen = gen_total + mp.get("gen_running", 0.0)
                                    m_mono = time.monotonic()
                                    if prev_metrics_cum is not None and prev_metrics_mono is not None:
                                        dt_m = m_mono - prev_metrics_mono
                                        if prev_metrics_total is not None and gen_total < prev_metrics_total:
                                            # Server counter reset
                                            prev_metrics_cum = cum_gen
                                            prev_metrics_total = gen_total
                                            prev_metrics_mono = m_mono
                                            consec_metrics_dips = 0
                                            held_metrics_tok_s = None
                                            held_metrics_mono = m_mono
                                        elif cum_gen < prev_metrics_cum:
                                            consec_metrics_dips += 1
                                            no_running = (held_metrics_reqs is not None and held_metrics_reqs.get("running", 0) == 0)
                                            if consec_metrics_dips >= 2 or no_running:
                                                # Cancelled stream or restart before first completion: rebaseline cleanly
                                                prev_metrics_cum = cum_gen
                                                prev_metrics_total = gen_total
                                                prev_metrics_mono = m_mono
                                                consec_metrics_dips = 0
                                                held_metrics_tok_s = 0.0
                                                held_metrics_mono = m_mono
                                            else:
                                                # Single-tick finish-race dip: preserve high-water without refreshing hold
                                                prev_metrics_total = max(prev_metrics_total or 0.0, gen_total)
                                                prev_metrics_mono = m_mono
                                        elif dt_m > 0.05:
                                            consec_metrics_dips = 0
                                            held_metrics_tok_s = (cum_gen - prev_metrics_cum) / dt_m
                                            held_metrics_mono = m_mono
                                            prev_metrics_cum = cum_gen
                                            prev_metrics_total = gen_total
                                            prev_metrics_mono = m_mono
                                    else:
                                        prev_metrics_cum = cum_gen
                                        prev_metrics_total = gen_total
                                        prev_metrics_mono = m_mono
                            elif merr and not self._last_api_ok:
                                self._last_api_err = merr

                    # Apply held health/metrics rate across intermediate non-poll ticks
                    if tok_s is None:
                        if held_health_mono is not None and (now_mono - held_health_mono) <= 2.5 and held_health_tok_s is not None:
                            tok_s = held_health_tok_s
                            tok_src = "health_live"
                            if reqs is None and held_health_reqs is not None:
                                reqs = dict(held_health_reqs)
                        elif held_metrics_mono is not None and (now_mono - held_metrics_mono) <= 2.5:
                            if held_metrics_tok_s is not None:
                                tok_s = held_metrics_tok_s
                                tok_src = "metrics_delta"
                            if reqs is None and held_metrics_reqs is not None:
                                reqs = dict(held_metrics_reqs)

                    if cur_stats is not None or self._last_topology is None or (self._last_health is not None and self._last_stats is None):
                        with self._lock:
                            cached_probes = dict(self._last_node_probes)
                        topo = self._update_topology(cur_stats or self._last_stats, self._last_health, node_probes=cached_probes)
                    else:
                        topo = self._last_topology
                    remote_layers = sum(1 for x in topo["placement"]["layers"] if not x.get("local_complete"))

                    derived = derive_step_metrics(
                        prev_stats,
                        cur_stats,
                        dt_s=dt_s,
                        remote_layers=remote_layers,
                        prev_workers_health=prev_workers,
                        cur_workers_health=cur_workers,
                        tok_s=tok_s,
                        tok_src=tok_src,
                        requests_info=reqs,
                        worker_idle_ms=idle_map,
                        burst=burst,
                        span_ms=span_ms,
                        api_ok=self._last_api_ok,
                    )
                    if derived["reset"]:
                        self._epoch += 1

                    with self._lock:
                        self._seq += 1
                        self._last_workers_health = cur_workers
                        afd_ref = self._last_stats if self._last_coord_ok else None
                        host_block: dict[str, Any] = {"swap_mb": self._last_swap_mb}
                        if isinstance(afd_ref, dict):
                            if "host_rss_bytes" in afd_ref:
                                host_block["host_rss_gib"] = round(float(afd_ref["host_rss_bytes"]) / GIB, 1)
                            if "engram_bytes" in afd_ref:
                                host_block["engram_gib"] = round(float(afd_ref["engram_bytes"]) / GIB, 1)
                            if "active_snapshots" in afd_ref:
                                host_block["active_snapshots"] = int(afd_ref.get("active_snapshots", 0))
                        # Per-node VRAM/memory summary (skip padded 0-byte slots on 1x GPU rigs)
                        coord_gpus = []
                        if isinstance(afd_ref, dict) and afd_ref.get("gpu_vram_used_bytes"):
                            u = afd_ref["gpu_vram_used_bytes"]
                            t = afd_ref.get("gpu_vram_total_bytes") or u
                            for idx in range(len(u)):
                                u_b = float(u[idx])
                                t_b = float(t[idx]) if idx < len(t) else 0.0
                                if u_b <= 0 and t_b <= 0:
                                    continue
                                coord_gpus.append({
                                    "i": idx,
                                    "vram_gib": round(u_b / GIB, 2),
                                    "vram_total_gib": round(t_b / GIB, 2) if t_b > 0 else 96.0,
                                })
                        sample = {
                            "seq": self._seq,
                            "t_ms": int(time.time() * 1000),
                            "dt_ms": int(round(dt_s * 1000.0)),
                            "epoch": self._epoch,
                            "state": derived["state"],
                            "reset": derived["reset"],
                            "clamped": derived["clamped"],
                            "tok_s": derived["tok_s"],
                            "tok_src": derived["tok_src"],
                            "requests": derived["requests"],
                            "workers": derived["workers"],
                            "step": derived["step"],
                            "gpu": coord_gpus or None,
                            "host": host_block,
                        }
                        self._ring.append(sample)

                    if cur_workers:
                        prev_workers = cur_workers
                    if cur_stats is not None:
                        prev_stats = cur_stats
                except Exception as exc:
                    self._last_coord_err = f"poller error: {exc}"

                sleep_s = max(0.02, (self._interval_ms / 1000.0) - (time.monotonic() - now_mono))
                self._stop.wait(sleep_s)
        finally:
            for cli in clients.values():
                cli.close()
            self.stop()

    def get_payload(
        self,
        since: int | None = None,
        limit: int = 240,
        include_static: bool = False,
        client_topo_ver: int | None = None,
    ) -> dict[str, Any]:
        if self._fixture is not None:
            tel = self._fixture.get("telemetry") if isinstance(self._fixture.get("telemetry"), dict) else self._fixture
            raw_samples = list(tel.get("samples") or [])
            if since is not None:
                samples = [s for s in raw_samples if int(s.get("seq", 0)) > since]
            else:
                samples = raw_samples[-max(1, min(2400, limit)):]
            if len(samples) > limit:
                samples = samples[-limit:]
            seq_head = int(tel.get("seq_head") or (raw_samples[-1].get("seq", len(raw_samples)) if raw_samples else 0))
            resp: dict[str, Any] = {
                "schema": "hybridafd.telemetry.v2",
                "source": "fixture",
                "epoch": int(tel.get("epoch", 1)),
                "topo_ver": 1,
                "seq_head": seq_head,
                "interval_ms": int(tel.get("interval_ms", 500)),
                "capacity": 2400,
                "server_time_ms": int(tel.get("server_time_ms") or (raw_samples[-1].get("t_ms") if raw_samples else int(time.time() * 1000))),
                "gap": False,
                "planes": tel.get("planes") or {
                    "coordinator": {"ok": True, "mode": "fixture", "fast_safe": True, "age_ms": 0, "polls": len(raw_samples), "skipped_busy": 0, "error": None},
                    "api": {"ok": True, "mode": "fixture", "age_ms": 0, "error": None},
                    "workers": {},
                    "host": {"ok": True, "age_ms": 0},
                },
                "samples": samples,
            }
            if include_static or (client_topo_ver is not None and client_topo_ver != 1):
                topo_src = tel.get("topology") or (self._fixture.get("snapshot") or {}).get("topology")
                if isinstance(topo_src, dict):
                    resp["topology"] = schema_mod.sanitize_ips(schema_mod.normalize_topology(topo_src))
                eng_meta = tel.get("engine_meta") or (self._fixture.get("snapshot") or {}).get("engine") or {}
                resp["engine_meta"] = {
                    "max_slots": int(eng_meta.get("max_slots") or 16),
                    "max_context": int(eng_meta.get("max_context") or 131072),
                    "pingpong": int(eng_meta.get("pingpong", 1)),
                    "stats_schema": int(eng_meta.get("stats_schema", 2)),
                }
            return resp

        self.ensure_running()
        now_mono = time.monotonic()
        with self._lock:
            ring_list = list(self._ring)
            gap = False
            if since is not None and ring_list:
                if since < ring_list[0]["seq"] - 1:
                    gap = True
                samples = [s for s in ring_list if s["seq"] > since]
            else:
                samples = ring_list[-max(1, min(2400, limit)):]
            if len(samples) > limit:
                samples = samples[-limit:]

            worker_planes = {}
            for wid, ok in self._last_worker_ok.items():
                worker_planes[wid] = {
                    "ok": ok,
                    "hz": round(1000.0 / self._interval_ms, 1),
                    "age_ms": int(round((now_mono - self._last_worker_mono[wid]) * 1000.0)) if wid in self._last_worker_mono else None,
                    "error": self._last_worker_err.get(wid),
                }

            resp: dict[str, Any] = {
                "schema": "hybridafd.telemetry.v2",
                "source": "live",
                "epoch": self._epoch,
                "topo_ver": self._topo_ver,
                "seq_head": self._seq,
                "interval_ms": self._interval_ms,
                "capacity": 2400,
                "server_time_ms": int(time.time() * 1000),
                "gap": gap,
                "planes": {
                    "coordinator": {
                        "ok": self._last_coord_ok,
                        "mode": self._gate.effective_mode,
                        "fast_safe": self._gate.fast_safe,
                        "age_ms": int(round((now_mono - self._last_coord_mono) * 1000.0)) if self._last_coord_mono is not None else None,
                        "polls": self._gate.polls,
                        "skipped_busy": self._gate.skipped_busy,
                        "error": self._last_coord_err,
                    },
                    "api": {
                        "ok": self._last_api_ok,
                        "mode": self._gate.effective_mode,
                        "age_ms": int(round((now_mono - self._last_api_mono) * 1000.0)) if self._last_api_mono is not None else None,
                        "error": self._last_api_err,
                    },
                    "workers": worker_planes,
                    "host": {
                        "ok": self._last_swap_mb is not None,
                        "age_ms": int(round((now_mono - self._last_host_mono) * 1000.0)) if self._last_host_mono is not None else None,
                    },
                },
                "samples": samples,
            }
            if include_static or (client_topo_ver is not None and client_topo_ver != self._topo_ver):
                topo = self._last_topology or schema_mod.adapt_live_stats_to_topology(self._last_stats, self._last_health, self._cfg)
                afd = self._last_stats or {}
                hlth = self._last_health or {}
                resp["topology"] = schema_mod.sanitize_ips(topo)
                resp["engine_meta"] = {
                    "max_slots": int(afd.get("max_slots") or hlth.get("max_batch_size") or 16),
                    "max_context": int(afd.get("max_context") or 131072),
                    "pingpong": int(afd.get("pingpong", 1 if afd.get("pingpong_enabled") else 0)),
                    "stats_schema": int(afd.get("stats_schema", 0)),
                }
            return resp


# =============================================================================
# HTTP Server Factory (Clean, Reusable in Tests & CLI)
# =============================================================================
def default_receipt_roots() -> list[Path]:
    roots: list[Path] = []
    for cand in (
        REPO_ROOT / "benchmarks" / "receipts",
        DASH_ROOT / "receipts",
    ):
        if cand.exists():
            roots.append(cand)
    return roots


def _resolve_ui_static_path(url_path: str) -> Path | None:
    """Resolve a URL path safely within UI_DIR, rejecting path traversal."""
    rel = unquote(url_path).lstrip("/")
    if not rel:
        rel = "index.html"
    # Reject null bytes or explicit traversal segments
    if "\x00" in rel:
        return None
    ui_root = UI_DIR.resolve()
    try:
        candidate = (ui_root / rel).resolve()
    except OSError:
        return None
    if os.path.commonpath([str(ui_root), str(candidate)]) != str(ui_root):
        return None
    if not candidate.is_file():
        return None
    if candidate.suffix.lower() not in STATIC_MIME_TYPES:
        return None
    return candidate


def _is_loopback_host(host: str) -> bool:
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _parse_host_header(raw_host: str) -> tuple[str, int | None] | None:
    s = raw_host.strip()
    if not s or any(ch in s for ch in (" ", "\t", "\r", "\n", "/", "@")):
        return None
    if s.startswith("["):
        end = s.find("]")
        if end < 0:
            return None
        host = s[1:end].lower()
        rest = s[end + 1 :]
        if not rest:
            return host, None
        if not rest.startswith(":") or not rest[1:].isdigit():
            return None
        return host, int(rest[1:])
    if ":" in s:
        host, port_s = s.rsplit(":", 1)
        if not host or not port_s.isdigit():
            return None
        return host.lower(), int(port_s)
    return s.lower(), None


def _host_allowed(raw_host: str | None, bind_host: str, bind_port: int) -> bool:
    if not raw_host:
        return False
    parsed = _parse_host_header(raw_host)
    if parsed is None:
        return False
    req_host, req_port = parsed
    if bind_port > 0 and req_port is not None and req_port != bind_port:
        return False
    bh = bind_host.strip().lower()
    if _is_loopback_host(bh):
        return _is_loopback_host(req_host)
    if bh in ("0.0.0.0", "::", "*"):
        return True
    return req_host == bh or _is_loopback_host(req_host)


def _origin_allowed(raw_origin: str | None, raw_host: str | None) -> bool:
    if not raw_origin:
        return True
    if not raw_host:
        return False
    parsed = urlparse(raw_origin.strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return False
    return parsed.netloc.lower() == raw_host.strip().lower()


def _bearer_authorized(auth_header: str | None, expected_key: str) -> bool:
    if not expected_key or not auth_header:
        return False
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    try:
        return hmac.compare_digest(parts[1].strip().encode("utf-8"), expected_key.encode("utf-8"))
    except (TypeError, ValueError):
        return False


def create_server(
    host: str = "127.0.0.1",
    port: int = 8088,
    *,
    cluster_cfg: dict[str, Any] | None = None,
    receipt_roots: list[Path] | None = None,
    allow_ssh: bool = False,
    telemetry_fixture: dict[str, Any] | None = None,
    api_key: str = "",
    allow_lan: bool = False,
) -> tuple[ThreadingHTTPServer, TelemetryHub, BenchmarkCatalog]:
    cfg = dict(cluster_cfg or {})
    roots = list(receipt_roots) if receipt_roots is not None else default_receipt_roots()
    hub = TelemetryHub(cfg, allow_ssh=allow_ssh, telemetry_fixture=telemetry_fixture)
    catalog = BenchmarkCatalog(roots)
    require_api_auth = bool(allow_lan or not _is_loopback_host(host))

    class UniversalHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.request.settimeout(15.0)

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_bytes(
            self,
            raw: bytes,
            content_type: str,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if content_type.startswith("text/html"):
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'",
                )
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(
            self,
            obj: Any,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status, extra_headers=extra_headers)

        def do_GET(self) -> None:
            raw_host = self.headers.get("Host")
            bind_port = int(getattr(self.server, "server_port", port) or port)
            if not _host_allowed(raw_host, host, bind_port):
                self._send_json({"ok": False, "error": "forbidden_host"}, status=403)
                return
            if not _origin_allowed(self.headers.get("Origin"), raw_host):
                self._send_json({"ok": False, "error": "forbidden_origin"}, status=403)
                return

            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/api/health":
                self._send_json({"ok": True, "dashboard": "live", "schema": "hybridafd.dashboard.v3"})
                return

            if path.startswith("/api/") and require_api_auth:
                if not _bearer_authorized(self.headers.get("Authorization"), api_key):
                    self._send_json(
                        {"ok": False, "error": "unauthorized"},
                        status=401,
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return

            if path == "/api/snapshot":
                force = qs.get("force", ["0"])[0] == "1"
                self._send_json(hub.build_snapshot(force=force))
                return

            if path in ("/api/telemetry", "/api/live"):
                since_s = qs.get("since", [None])[0]
                tv_s = qs.get("topo_ver", [None])[0]
                try:
                    since = int(since_s) if since_s is not None else None
                    limit = int(qs.get("limit", ["240"])[0])
                    client_tv = int(tv_s) if tv_s is not None else None
                except ValueError:
                    self._send_json({"error": "Invalid since, limit, or topo_ver"}, 400)
                    return
                include_static = qs.get("static", ["0"])[0] == "1" or path == "/api/live"
                self._send_json(
                    hub.get_payload(
                        since=since,
                        limit=limit,
                        include_static=include_static,
                        client_topo_ver=client_tv,
                    )
                )
                return

            if path == "/api/benchmarks":
                refresh = qs.get("refresh", ["0"])[0] == "1"
                cat_out = dict(catalog.load(force=refresh))
                cat_out.pop("coalesced_runs", None)
                self._send_json(cat_out)
                return

            if path.startswith("/api/card/") and path.endswith(".svg"):
                run_id = unquote(path[len("/api/card/") : -len(".svg")])
                cat = catalog.load(force=False)
                # Prefer coalesced sibling view when run_id is a coalesced anchor (matches README card!)
                run = next((r for r in (cat.get("coalesced_runs") or []) if r.get("id") == run_id), None)
                if run is None:
                    run = next((r for r in cat["runs"] if r.get("id") == run_id), None)
                if run is None:
                    self._send_json({"error": f"Unknown benchmark run_id: {run_id}"}, 404)
                    return
                svg_str = card_svg_mod.render_summary_card_svg(run)
                self._send_bytes(svg_str.encode("utf-8"), "image/svg+xml; charset=utf-8", status=200)
                return

            if not path.startswith("/api/"):
                static_file = _resolve_ui_static_path(path)
                if static_file is not None:
                    mime = STATIC_MIME_TYPES[static_file.suffix.lower()]
                    self._send_bytes(static_file.read_bytes(), mime, status=HTTPStatus.OK)
                    return

            self._send_json({"error": "Not found"}, 404)

    class _DashboardServer(ThreadingHTTPServer):
        allow_reuse_address = True

    try:
        if ipaddress.ip_address(host.strip("[]")).version == 6:
            _DashboardServer.address_family = socket.AF_INET6
    except ValueError:
        pass
    srv = _DashboardServer((host.strip("[]"), port), UniversalHandler)
    return srv, hub, catalog


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HybridAFD Dashboard — Universal Schema-Driven Telemetry & Benchmark Server")
    ap.add_argument("--host", default=os.environ.get("HYBRIDAFD_DASH_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("HYBRIDAFD_DASH_PORT", "8088")))
    ap.add_argument("--allow-lan", action="store_true", help="Permit non-loopback bind (requires HYBRIDAFD_API_KEY Bearer auth)")
    ap.add_argument("--coordinator", help="Coordinator base URL (e.g. http://127.0.0.1:8090 or :8091; derives /afd_stats, /health, /metrics)")
    ap.add_argument("--cluster-config", help="Optional JSON file describing live cluster nodes/links/endpoints")
    ap.add_argument("--coordinator-api", help="Coordinator /health URL (e.g. http://192.0.2.10:8090/health)")
    ap.add_argument("--coordinator-stats", help="Coordinator /afd_stats URL (e.g. http://192.0.2.10:8091/afd_stats)")
    ap.add_argument("--coordinator-metrics", help="Coordinator Prometheus /metrics URL (e.g. http://192.0.2.10:8090/metrics)")
    ap.add_argument("--worker-health", action="append", default=[], help="Metal worker AFD_OP_HEALTH target [id=]host:port")
    ap.add_argument("--receipts-dir", action="append", default=[], help="Directory of benchmark receipts to scan (repeatable)")
    ap.add_argument("--no-default-receipts", action="store_true", help="Scan only explicitly passed --receipts-dir paths")
    ap.add_argument("--telemetry-fixture", help="Optional offline telemetry fixture JSON for deterministic Live Console replay")
    ap.add_argument("--allow-ssh", action="store_true", help="Enable optional SSH hardware probing for configured ssh_host nodes")
    args = ap.parse_args(argv)

    api_key = os.environ.get("HYBRIDAFD_API_KEY", "").strip()
    is_non_loopback = not _is_loopback_host(args.host)
    if is_non_loopback and not args.allow_lan:
        print(
            f"ERROR: Refusing non-loopback HybridAFD Dashboard bind on {args.host}:{args.port} without --allow-lan.",
            file=sys.stderr,
        )
        return 2
    if (args.allow_lan or is_non_loopback) and not api_key:
        print(
            f"ERROR: Refusing non-loopback Dashboard bind on {args.host}:{args.port} without HYBRIDAFD_API_KEY "
            "(set HYBRIDAFD_API_KEY so /api/* is never exposed unauthenticated on LAN).",
            file=sys.stderr,
        )
        return 2
    if api_key and not api_key.isascii():
        print(
            "ERROR: HYBRIDAFD_API_KEY must contain ASCII characters only.",
            file=sys.stderr,
        )
        return 2

    cfg: dict[str, Any] = {}
    if args.cluster_config:
        try:
            cfg = json.loads(Path(args.cluster_config).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"ERROR: Failed to read --cluster-config '{args.cluster_config}': {exc}", file=sys.stderr)
            return 2
    if args.coordinator:
        base = args.coordinator.rstrip("/")
        parsed_c = urlparse(base)
        cfg.setdefault("coordinator", {})
        if parsed_c.port == 8091:
            c_host = parsed_c.hostname or "127.0.0.1"
            if ":" in c_host and not c_host.startswith("["):
                c_host = f"[{c_host}]"
            api_base = urlunparse((parsed_c.scheme or "http", f"{c_host}:8090", "", "", "", ""))
            cfg["coordinator"].setdefault("stats_url", f"{base}/afd_stats")
            cfg["coordinator"].setdefault("api_url", f"{api_base}/health")
            cfg["coordinator"].setdefault("metrics_url", f"{api_base}/metrics")
        else:
            cfg["coordinator"].setdefault("stats_url", f"{base}/afd_stats")
            cfg["coordinator"].setdefault("api_url", f"{base}/health")
            cfg["coordinator"].setdefault("metrics_url", f"{base}/metrics")
    if args.coordinator_api or args.coordinator_stats or args.coordinator_metrics:
        cfg.setdefault("coordinator", {})
        if args.coordinator_api:
            cfg["coordinator"]["api_url"] = args.coordinator_api
        if args.coordinator_stats:
            cfg["coordinator"]["stats_url"] = args.coordinator_stats
        if args.coordinator_metrics:
            cfg["coordinator"]["metrics_url"] = args.coordinator_metrics
    if args.worker_health:
        wh = cfg.setdefault("worker_health_tcp", {})
        for item in args.worker_health:
            if "=" in item:
                wid, addr = item.split("=", 1)
                wh[wid.strip()] = addr.strip()
            else:
                wh["mac"] = item.strip()

    fixture_data: dict[str, Any] | None = None
    if args.telemetry_fixture:
        try:
            fixture_data = json.loads(Path(args.telemetry_fixture).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"ERROR: Failed to read --telemetry-fixture '{args.telemetry_fixture}': {exc}", file=sys.stderr)
            return 2

    roots: list[Path] = []
    if not args.no_default_receipts:
        roots.extend(default_receipt_roots())
    for d in args.receipts_dir:
        roots.append(Path(d))

    try:
        srv, hub, _catalog = create_server(
            args.host,
            args.port,
            cluster_cfg=cfg,
            receipt_roots=roots,
            allow_ssh=args.allow_ssh,
            telemetry_fixture=fixture_data,
            api_key=api_key,
            allow_lan=args.allow_lan,
        )
    except OSError as exc:
        print(f"ERROR: Cannot bind HybridAFD Dashboard on {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 2
    disp_host = f"[{args.host}]" if ":" in args.host and not args.host.startswith("[") else args.host
    print(f"HybridAFD Dashboard listening on http://{disp_host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
