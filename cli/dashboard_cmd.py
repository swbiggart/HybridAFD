# SPDX-License-Identifier: Apache-2.0
"""HybridAFD Dashboard launcher (`./hybridafd dashboard`)."""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Any
from urllib.parse import urlparse, urlunparse

from cli.catalog import REPO_ROOT
from cli.errors import HybridAFDError


def _is_loopback_host(host: str) -> bool:
    return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}


def _replace_port(url: str, new_port: int, path: str) -> str:
    p = urlparse(url)
    host = p.hostname or "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return urlunparse((p.scheme or "http", f"{host}:{new_port}", path, "", "", ""))


def _resolve_coordinator_endpoints(
    *,
    model: str | None,
    coordinator: str | None,
    coordinator_api: str | None,
    coordinator_stats: str | None,
    coordinator_metrics: str | None,
) -> tuple[str, str, str, str]:
    """Resolve (display_coordinator, stats_url, api_url, metrics_url) cleanly for split-port coordinators."""
    is_split_sidecar = (model == "deepseek-v41-flash")
    if coordinator:
        base = coordinator.rstrip("/")
        parsed = urlparse(base)
        if parsed.port == 8091:
            stats_default = f"{base}/afd_stats"
            api_default = _replace_port(base, 8090, "/health")
            metrics_default = _replace_port(base, 8090, "/metrics")
        elif is_split_sidecar and parsed.port in (None, 8090):
            stats_default = _replace_port(base, 8091, "/afd_stats")
            api_default = f"{base}/health"
            metrics_default = f"{base}/metrics"
        else:
            stats_default = f"{base}/afd_stats"
            api_default = f"{base}/health"
            metrics_default = f"{base}/metrics"
        display = base
    elif is_split_sidecar:
        display = "http://127.0.0.1:8091"
        stats_default = "http://127.0.0.1:8091/afd_stats"
        api_default = "http://127.0.0.1:8090/health"
        metrics_default = "http://127.0.0.1:8090/metrics"
    else:
        display = "http://127.0.0.1:8090"
        stats_default = "http://127.0.0.1:8090/afd_stats"
        api_default = "http://127.0.0.1:8090/health"
        metrics_default = "http://127.0.0.1:8090/metrics"

    stats_url = str(coordinator_stats or stats_default)
    api_url = str(coordinator_api or api_default)
    if coordinator_metrics:
        metrics_url = str(coordinator_metrics)
    elif coordinator_api:
        p = urlparse(api_url)
        ap = (p.path or "").rstrip("/")
        mp = (ap[: -len("/health")] + "/metrics") if ap.endswith("/health") else "/metrics"
        metrics_url = urlunparse((p.scheme or "http", p.netloc, mp, "", "", ""))
    else:
        metrics_url = metrics_default
    return display, stats_url, api_url, metrics_url


def run_dashboard_cmd(args: Any, *, run_fn: Any = subprocess.run) -> dict[str, Any]:
    """Launch the full HybridAFD Dashboard telemetry & benchmark server."""
    server_script = REPO_ROOT / "dashboard" / "server.py"
    host = str(getattr(args, "host", "127.0.0.1") or "127.0.0.1")
    port = int(getattr(args, "port", 8088) or 8088)
    model = getattr(args, "model", None)
    coordinator, stats_url, api_url, metrics_url = _resolve_coordinator_endpoints(
        model=model,
        coordinator=getattr(args, "coordinator", None),
        coordinator_api=getattr(args, "coordinator_api", None),
        coordinator_stats=getattr(args, "coordinator_stats", None),
        coordinator_metrics=getattr(args, "coordinator_metrics", None),
    )
    worker_health = [str(w).strip() for w in (getattr(args, "worker_health", None) or []) if str(w).strip()]
    receipts_dir = [str(d).strip() for d in (getattr(args, "receipts_dir", None) or []) if str(d).strip()]
    no_bundled = bool(getattr(args, "no_bundled_receipts", False))
    api_key = str(getattr(args, "api_key", None) or os.environ.get("HYBRIDAFD_API_KEY") or "").strip()
    coord_api_key = str(
        getattr(args, "coordinator_api_key", None) or os.environ.get("HYBRIDAFD_COORDINATOR_API_KEY") or ""
    ).strip()
    worker_token = str(getattr(args, "token", None) or os.environ.get("HYBRIDAFD_TOKEN") or "").strip()
    allow_lan = bool(getattr(args, "allow_lan", False))
    dry_run = bool(getattr(args, "dry_run", False))

    if not allow_lan and not _is_loopback_host(host):
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Refusing to bind HybridAFD Dashboard on non-loopback host '{host}' without explicit --allow-lan.",
            fix="Keep --host 127.0.0.1 (default) or pass --allow-lan with HYBRIDAFD_API_KEY on a trusted private LAN.",
        )

    if allow_lan and not api_key:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Refusing --allow-lan on '{host}:{port}' without non-empty HYBRIDAFD_API_KEY (or --api-key).",
            fix="Set HYBRIDAFD_API_KEY='<secret>' before launching with --allow-lan so /api/* is never exposed unauthenticated.",
        )

    if api_key and not api_key.isascii():
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "HYBRIDAFD_API_KEY / --api-key must contain ASCII characters only (HTTP Authorization header requirement).",
            fix="Use an ASCII secret for HYBRIDAFD_API_KEY.",
        )

    if coord_api_key and not coord_api_key.isascii():
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "HYBRIDAFD_COORDINATOR_API_KEY / --coordinator-api-key must contain ASCII characters only.",
            fix="Use an ASCII secret for HYBRIDAFD_COORDINATOR_API_KEY.",
        )

    if not dry_run and not server_script.is_file():
        raise HybridAFDError(
            "ERR_BINARY_MISSING",
            f"HybridAFD Dashboard server script not found: {server_script}",
            fix="Ensure `dashboard/server.py` is present in the HybridAFD repository/container.",
            details={"server_script": str(server_script)},
        )

    # Never pass secrets in ps-visible argv; pass strictly via env vars.
    argv = [
        sys.executable,
        str(server_script),
        "--host", host,
        "--port", str(port),
        "--coordinator-stats", stats_url,
        "--coordinator-api", api_url,
        "--coordinator-metrics", metrics_url,
    ]
    for wh in worker_health:
        argv.extend(["--worker-health", wh])
    if no_bundled:
        argv.append("--no-default-receipts")
    for rd in receipts_dir:
        argv.extend(["--receipts-dir", rd])
    if allow_lan:
        argv.append("--allow-lan")

    payload: dict[str, Any] = {
        "ok": True,
        "mode": "dry_run" if dry_run else "running",
        "url": f"http://{host}:{port}",
        "coordinator": coordinator,
        "coordinator_stats": stats_url,
        "coordinator_api": api_url,
        "coordinator_metrics": metrics_url,
        "worker_health": worker_health,
        "auth": "env: HYBRIDAFD_API_KEY" if api_key else "none",
        "coordinator_auth": (
            "env: HYBRIDAFD_COORDINATOR_API_KEY"
            if coord_api_key
            else ("env: HYBRIDAFD_API_KEY" if api_key else "none")
        ),
        "command": argv,
    }
    if dry_run:
        return payload

    env = os.environ.copy()
    if api_key:
        env["HYBRIDAFD_API_KEY"] = api_key
    if coord_api_key:
        env["HYBRIDAFD_COORDINATOR_API_KEY"] = coord_api_key
    if worker_token:
        env["HYBRIDAFD_TOKEN"] = worker_token
    proc = run_fn(argv, env=env, check=False)
    rc = int(getattr(proc, "returncode", 0) or 0)
    payload["returncode"] = rc
    payload["ok"] = (rc == 0)
    return payload


def format_dashboard_human(payload: dict[str, Any]) -> str:
    prefix = "[dry-run] " if payload.get("mode") == "dry_run" else ""
    lines = [
        f"{prefix}HybridAFD Dashboard",
        f"  URL         : {payload['url']}",
        f"  Stats       : {payload.get('coordinator_stats', payload['coordinator'])}",
        f"  API/Metrics : {payload.get('coordinator_api', '')} ({payload.get('coordinator_metrics', '')})",
    ]
    if payload.get("worker_health"):
        lines.append(f"  Workers     : {', '.join(payload['worker_health'])}")
    return "\n".join(lines)
