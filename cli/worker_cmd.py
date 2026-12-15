# SPDX-License-Identifier: Apache-2.0
"""Mac Apple Silicon Metal 4 worker launcher (`./hybridafd worker`).

Zero SSH, zero remote commands. Runs local macOS sanity checks, auto-detects a
non-loopback LAN IPv4 address (or honors `--bind`), passes the shared-secret
handshake token via environment variable (`HYBRIDAFD_TOKEN`, never `ps`-visible
argv), launches the TCP-only Metal 4 worker, and prints a minimal copy-paste
`./hybridafd serve ...` 1-liner for the Linux GPU box.
"""
from __future__ import annotations

import ipaddress
import json
import os
import platform
import re
import secrets
import socket
import subprocess
from pathlib import Path
from typing import Any

from cli import expert_contract
from cli.catalog import (
    Catalog,
    REPO_ROOT,
    model_layer_stats as model_layer_stats,
    model_local_layer_bounds as model_local_layer_bounds,
    resolve_effective_local_layers,
)
from cli.download_cmd import validate_local_weights
from cli.errors import HybridAFDError
from cli.ports import DEFAULT_RDMA_PORT, DEFAULT_WORKER_PORT
from cli.schemas import TUNING_SCHEMA
from cli.afd_adapter import mac_feasibility_scratch_gib
from cli.plan_cmd import MAC_SCRATCH_GIB as MAC_SCRATCH_GIB, mac_wired_cap_gib

VALID_LINK_TOPOLOGIES = (
    "single_10gbe",
    "dual_10gbe_striped",
    "single_25gbe",
    "dual_25gbe_striped",
    "single_100gbe",
    "dual_100gbe_striped",
    "single_40g_usb4",
    "dual_40g_usb4",
)
VALID_EP_TRANSPORTS = ("auto", "rdma", "tcp")
DIRECT_HF_QUANT_FAMILIES = frozenset(("bf16", "fp8", "mxfp4", "nvfp4"))


def _validate_direct_hf(model: dict[str, Any], direct_hf: bool) -> None:
    if direct_hf and model.get("quant_family", "mxfp4") not in DIRECT_HF_QUANT_FAMILIES:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--direct-hf only supports Official HF Big-4 (bf16, fp8, mxfp4, nvfp4), not {model.get('slug')} ({model.get('quant_family')!r}).",
            fix="Omit --direct-hf for non-Big-4 checkpoints.",
        )


def _engine_link_topology(link_topology: str) -> str:
    """Map user-facing link topology label onto the engine wire protocol topology."""
    if link_topology in ("dual_10gbe_striped", "dual_25gbe_striped", "dual_100gbe_striped", "dual_40g_usb4"):
        return "dual_10gbe_striped"
    return "single_10gbe"


def _normalize_rdma_gid(raw: Any) -> str:
    if raw is None:
        return "auto"
    val = str(raw).strip().lower()
    if not val or val == "auto":
        return "auto"
    try:
        idx = int(val)
    except ValueError:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--rdma-gid must be 'auto' or an integer in 0..255 (got {raw!r}).") from None
    if not (0 <= idx <= 255):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--rdma-gid must be 'auto' or an integer in 0..255 (got {raw!r}).")
    return str(idx)


def _is_loopback_ip(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return ip in ("localhost", "127.0.0.1", "::1")


def detect_lan_ip() -> str:
    """Detect the primary non-loopback LAN IPv4 address locally (zero network traffic)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # RFC 5737 TEST-NET-1 destination: no packets are sent on UDP connect()
            s.connect(("192.0.2.1", 80))
            ip = s.getsockname()[0]
            if ip and not _is_loopback_ip(ip):
                return ip
        finally:
            s.close()
    except OSError:
        pass
    return "127.0.0.1"


def probe_mac_local(*, run_fn: Any = subprocess.run) -> dict[str, Any]:
    """Read local macOS memory, iogpu.wired_limit_mb, swap, and chip slug."""
    info: dict[str, Any] = {
        "os": platform.system(),
        "arch": platform.machine(),
        "ram_gib": 0.0,
        "wired_limit_mb": None,
        "swap_used_mb": 0.0,
        "chip_slug": "apple_silicon",
    }
    if info["os"] != "Darwin":
        return info

    try:
        r = run_fn(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            info["ram_gib"] = round(int(r.stdout.strip()) / (1024 ** 3), 1)
    except Exception:
        pass

    try:
        r = run_fn(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            info["wired_limit_mb"] = int(r.stdout.strip())
    except Exception:
        pass

    try:
        r = run_fn(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            m = re.search(r"used\s*=\s*([0-9.]+)([MG])", r.stdout)
            if m:
                val = float(m.group(1))
                info["swap_used_mb"] = val * 1024.0 if m.group(2) == "G" else val
    except Exception:
        pass

    try:
        r = run_fn(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            brand = r.stdout.strip().lower()
            slug = re.sub(r"[^a-z0-9]+", "_", brand).strip("_")
            if slug:
                info["chip_slug"] = slug
    except Exception:
        pass

    return info


def resolve_worker_binary(model: dict[str, Any], explicit_bin: str | None = None) -> Path:
    if explicit_bin:
        return Path(explicit_bin).expanduser()
    wname = model["metal_worker"]
    if wname == "hybridafd-metal-mxfp4":
        return REPO_ROOT / ".build" / "bin" / "hybridafd-mac-worker"
    return REPO_ROOT / ".build" / "bin" / wname


def build_worker_argv(
    model: dict[str, Any],
    *,
    binary: Path,
    weights_dir: Path,
    local_layers: int,
    local_layer_mask: str | None = None,
    bind_ip: str,
    port: int,
    allow_peer: str | None,
    unsafe_no_auth: bool,
    tuning_path: Path | None,
    ep_world: int = 1,
    ep_rank: int = 0,
    link_topology: str = "single_10gbe",
    ep_transport: str = "auto",
    rdma_gid: str = "auto",
    rdma_peer: str | None = None,
    rdma_bind: str | None = None,
    rdma_port: int = DEFAULT_RDMA_PORT,
    rdma_devs: str | None = None,
    direct_hf: bool = False,
) -> list[str]:
    """Assemble child worker argv. Auth token is ALWAYS passed via `HYBRIDAFD_TOKEN` env var (never argv)."""
    qfam = model.get("quant_family", "mxfp4")
    if qfam in ("affine4", "affine8"):
        bits = "4" if qfam == "affine4" else "8"
        argv = [
            str(binary),
            "--bits", bits,
            "--model", str(weights_dir),
            "--start-layer", str(local_layers),
            "--bind", bind_ip,
            "--port", str(port),
        ]
    else:
        fp4_mode = model.get("fp4_mode", "nvfp4" if qfam == "nvfp4" else "mxfp4")
        argv = [
            str(binary),
            "--ckpt", str(weights_dir),
            "--start-layer", "0" if local_layer_mask else str(local_layers),
            "--fp4-mode", fp4_mode,
            "--bind", bind_ip,
            "--port", str(port),
        ]
        if local_layer_mask:
            argv.extend(["--local-layer-mask", local_layer_mask])

    if tuning_path is not None and tuning_path.exists():
        argv.extend(["--tuning", str(tuning_path)])
    if direct_hf:
        _validate_direct_hf(model, True)
        argv.append("--direct-hf")
    if unsafe_no_auth:
        argv.append("--unsafe-no-auth")
    if allow_peer:
        argv.extend(["--allow-peer", allow_peer])
    if ep_world > 1:
        argv.extend(["--ep-world", str(ep_world), "--ep-rank", str(ep_rank)])
        engine_topology = _engine_link_topology(link_topology)
        if engine_topology == "dual_10gbe_striped":
            argv.extend(["--link-topology", "dual_10gbe_striped"])
        else:
            argv.extend(["--ep-transport", ep_transport])
            if rdma_peer:
                argv.extend(["--rdma-peer", rdma_peer])
            if rdma_bind:
                argv.extend(["--rdma-bind", rdma_bind])
            argv.extend(["--rdma-port", str(rdma_port)])
            if ep_transport != "tcp":
                argv.extend(["--rdma-gid", rdma_gid])
                if rdma_devs:
                    argv.extend(["--rdma-devs", rdma_devs])
    return argv


def build_probe_only_worker_argv(
    *,
    binary: Path,
    bind_ip: str,
    port: int,
    allow_peer: str | None,
    unsafe_no_auth: bool,
    tuning_path: Path | None,
) -> list[str]:
    """Assemble child argv for weightless `--probe-only` worker (zero model/weights/local-layers)."""
    argv = [
        str(binary),
        "--probe-only",
        "--bind", bind_ip,
        "--port", str(port),
    ]
    if tuning_path is not None and tuning_path.exists():
        argv.extend(["--tuning", str(tuning_path)])
    if unsafe_no_auth:
        argv.append("--unsafe-no-auth")
    if allow_peer:
        argv.extend(["--allow-peer", allow_peer])
    return argv


def _run_probe_only_worker(
    args: Any,
    *,
    mac_probe_fn: Any = probe_mac_local,
    lan_ip_fn: Any = detect_lan_ip,
    run_fn: Any = subprocess.run,
) -> dict[str, Any]:
    """Execute weightless `./hybridafd worker --probe-only` (0 GiB model memory, zero weights)."""
    if getattr(args, "model", None):
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "`--probe-only` is weightless and does not accept `--model`.",
            fix="Omit `--model`, `--weights`, and `--local-layers` when launching `./hybridafd worker --probe-only`.",
        )
    if getattr(args, "weights", None):
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "`--probe-only` is weightless and does not accept `--weights`.",
            fix="Omit `--weights` when launching `./hybridafd worker --probe-only`.",
        )
    if getattr(args, "local_layers", None) is not None or getattr(args, "rank1_local_layers", None) is not None:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "`--probe-only` is weightless and does not accept `--local-layers` / `--rank1-local-layers`.",
            fix="Omit `--local-layers` when launching `./hybridafd worker --probe-only`.",
        )
    ep_world = int(getattr(args, "ep_world", 1) or 1)
    if ep_world != 1:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "`--probe-only` runs as a single-host probe daemon (`--ep-world 1` only).",
        )

    dry_run = bool(getattr(args, "dry_run", False))
    strict = bool(getattr(args, "strict", False))
    unsafe_no_auth = bool(getattr(args, "unsafe_no_auth", False))
    allow_peer = getattr(args, "allow_peer", None)
    port = int(getattr(args, "port", None) or DEFAULT_WORKER_PORT)
    if not (1 <= port <= 65535):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--port must be in 1..65535 (got {port}).")

    bind_ip = getattr(args, "bind", None) or lan_ip_fn()
    is_loopback = _is_loopback_ip(bind_ip)

    token = getattr(args, "token", None) or os.environ.get("HYBRIDAFD_TOKEN")
    token_generated = False
    if not token and not unsafe_no_auth:
        token = secrets.token_urlsafe(24)
        token_generated = True
    if not is_loopback and not token and not unsafe_no_auth:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Refusing non-loopback bind on {bind_ip} without shared-secret token.",
        )
    if unsafe_no_auth:
        token = None
        token_generated = False

    explicit_bin = getattr(args, "binary", None)
    binary = Path(explicit_bin).expanduser() if explicit_bin else (REPO_ROOT / ".build" / "bin" / "hybridafd-mac-worker")

    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    if not binary.exists():
        if not dry_run:
            raise HybridAFDError(
                "ERR_BINARY_MISSING",
                f"Metal worker binary not found: {binary}",
                fix="Build Apple Silicon workers with: `bash scripts/build_mac.sh`",
                details={"binary": str(binary)},
            )
        checks.append({"check": "binary", "status": "WARN", "detail": f"not built yet ({binary})"})
        warnings.append(f"Worker binary missing ({binary}); run `bash scripts/build_mac.sh`.")
    else:
        checks.append({"check": "binary", "status": "PASS", "detail": str(binary)})

    mac = mac_probe_fn()
    if mac.get("os") == "Darwin":
        wlim = mac.get("wired_limit_mb")
        if wlim is not None and wlim != 0:
            msg = f"iogpu.wired_limit_mb={wlim} (run `sudo sysctl iogpu.wired_limit_mb=0` before live serving)."
            warnings.append(msg)
            checks.append({"check": "wired_limit", "status": "WARN", "detail": msg})
        else:
            checks.append({"check": "wired_limit", "status": "PASS", "detail": "iogpu.wired_limit_mb=0"})
        swap_mb = float(mac.get("swap_used_mb") or 0.0)
        if swap_mb > 0.0:
            msg = f"macOS swap is active ({swap_mb:.0f} MB used)."
            warnings.append(msg)
            checks.append({"check": "swap", "status": "WARN", "detail": msg})
        else:
            checks.append({"check": "swap", "status": "PASS", "detail": "0 MB swap"})

    checks.append({"check": "model_memory", "status": "PASS", "detail": "0.0 GiB (weightless --probe-only)"})

    explicit_tuning = getattr(args, "tuning", None)
    tuning_path: Path | None = Path(explicit_tuning).expanduser() if explicit_tuning else None
    if tuning_path is not None and not tuning_path.exists():
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Explicit --tuning file not found: {tuning_path}",
        )

    if strict and warnings:
        raise HybridAFDError(
            "ERR_STRICT_WARNING",
            f"--strict escalated {len(warnings)} warning(s) to failure: {warnings[0]}",
            details={"warnings": warnings, "checks": checks},
        )

    argv = build_probe_only_worker_argv(
        binary=binary,
        bind_ip=bind_ip,
        port=port,
        allow_peer=allow_peer,
        unsafe_no_auth=unsafe_no_auth,
        tuning_path=tuning_path,
    )

    tok_prefix = f"HYBRIDAFD_TOKEN={token} " if token else ""
    probe_hint = f"{tok_prefix}# Target for cluster probe/tune: {bind_ip}:{port} (serve refuses AFD_CAP_PROBE_ONLY)"

    payload: dict[str, Any] = {
        "ok": True,
        "mode": "dry_run" if dry_run else "running",
        "probe_only": True,
        "model": None,
        "local_layers": None,
        "remote_layers": 0,
        "est_mac_gib": 0.0,
        "bind": f"{bind_ip}:{port}",
        "lan_ip": bind_ip,
        "port": port,
        "transport": "tcp",
        "wire_format": "bf16",
        "auth": "token (env: HYBRIDAFD_TOKEN)" if token else "none (unsafe; AFD_OP_BENCH_PROBE disabled)",
        "token_generated": token_generated,
        "allow_peer": allow_peer,
        "bench_probe_enabled": bool(token),
        "checks": checks,
        "warnings": warnings,
        "command": argv,
        "probe_target_hint": probe_hint,
    }
    if token_generated:
        payload["token"] = token

    if dry_run:
        return payload

    if not getattr(args, "json", False):
        print(format_worker_human(payload), flush=True)
        payload["_banner_printed"] = True

    env = os.environ.copy()
    if token:
        env["HYBRIDAFD_TOKEN"] = token
    elif unsafe_no_auth:
        env.pop("HYBRIDAFD_TOKEN", None)
        env.pop("AFD_TOKEN", None)
    if run_fn is subprocess.run and not getattr(args, "json", False):
        os.execvpe(argv[0], argv, env)
    proc = run_fn(argv, env=env, check=False)
    payload["returncode"] = getattr(proc, "returncode", 0)
    return payload


def _load_worker_lock_defaults(lock_path_raw: str) -> dict[str, Any]:
    p = Path(lock_path_raw).expanduser()
    if not p.is_file():
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Placement lockfile not found: {p}",
            fix="Generate a lockfile with `./hybridafd tune --worker <mac-ip:port> --lock-out hybridafd.lock.json`.",
        )
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Invalid lockfile JSON {p}: {exc}") from exc
    if not isinstance(doc, dict):
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Lockfile {p} must contain a JSON object.")
    schema = doc.get("schema")
    if schema not in ("hybridafd.placement_plan.v1", "fabrictune.placement_plan.v1"):
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Lockfile {p} has unsupported or missing schema {schema!r} (expected 'hybridafd.placement_plan.v1' or 'fabrictune.placement_plan.v1').",
            fix="Regenerate with `./hybridafd tune --worker <mac-ip:port> --lock-out hybridafd.lock.json`.",
        )
    ac = doc.get("adapter_config") if isinstance(doc.get("adapter_config"), dict) else {}
    return {
        "lock_path": str(p),
        "model": ac.get("model_slug"),
        "local_layers": ac.get("local_layers"),
        "rank1_local_layers": ac.get("rank1_local_layers"),
        "gpus": ac.get("tp"),
        "ep_world": ac.get("ep"),
        "link_topology": ac.get("link_topology"),
    }


def run_worker_cmd(
    args: Any,
    *,
    catalog: Catalog | None = None,
    mac_probe_fn: Any = probe_mac_local,
    lan_ip_fn: Any = detect_lan_ip,
    run_fn: Any = subprocess.run,
) -> dict[str, Any]:
    """Execute `./hybridafd worker` on Apple Silicon."""
    remote_quant = getattr(args, "remote_quant", None)
    if bool(getattr(args, "probe_only", False)):
        if remote_quant is not None:
            raise HybridAFDError("ERR_INVALID_ARGS", "A probe-only worker cannot supply expert checkpoint evidence.")
        return _run_probe_only_worker(
            args,
            mac_probe_fn=mac_probe_fn,
            lan_ip_fn=lan_ip_fn,
            run_fn=run_fn,
        )

    lock_raw = getattr(args, "lock", None)
    lock_defaults: dict[str, Any] = _load_worker_lock_defaults(lock_raw) if lock_raw else {}
    model_arg = getattr(args, "model", None) or lock_defaults.get("model")
    if not model_arg:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "Missing required `--model <slug>` argument (or pass `--lock <hybridafd.lock.json>` / `--probe-only`).",
        )
    cat = catalog or Catalog.load()
    model = cat.get_model(model_arg)
    slug = model["slug"]
    local_quant = model.get("quant_family")
    if remote_quant is not None:
        if (not expert_contract.supports_pair(slug, str(local_quant or ""), remote_quant)
                or not getattr(args, "direct_hf", False) or getattr(args, "unsafe_no_auth", False)):
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"Dual-quant worker ({slug} -> {remote_quant}) requires a supported pair, --direct-hf, and authentication.",
            )
        # Keep conservative per-layer Mac estimates for the remote quant without mutating the shared catalog object.
        remote_overrides: dict[str, Any] = {"quant_family": remote_quant, "fp4_mode": remote_quant}
        if slug == "nemotron-3-super-120b-bf16" and remote_quant == "nvfp4":
            remote_overrides["mac_per_layer_gib"] = 1.477
        elif slug == "qwen4-35b-bf16" and remote_quant == "fp8":
            remote_overrides["mac_per_layer_gib"] = 0.75
        elif slug == "qwen4-35b-fp8" and remote_quant == "bf16":
            remote_overrides["mac_per_layer_gib"] = 1.5
        model = dict(model, **remote_overrides)
    _validate_direct_hf(model, bool(getattr(args, "direct_hf", False)))
    raw_local_layers = getattr(args, "local_layers", None)
    if raw_local_layers is None and lock_defaults.get("local_layers") is not None:
        raw_local_layers = lock_defaults["local_layers"]
    local_layers = int(
        raw_local_layers if raw_local_layers is not None else model.get("default_local_layers", 0)
    )
    rank1_raw = getattr(args, "rank1_local_layers", None)
    if rank1_raw is None and lock_defaults.get("rank1_local_layers") is not None:
        lk_r1 = int(lock_defaults["rank1_local_layers"])
        if lk_r1 > local_layers:
            rank1_raw = lk_r1
    rank1_local_layers = int(rank1_raw) if rank1_raw is not None else None
    gpus_raw = getattr(args, "gpus", None)
    if gpus_raw is None and lock_defaults.get("gpus") is not None:
        gpus_raw = lock_defaults["gpus"]
    gpus = int(gpus_raw) if gpus_raw is not None else (2 if (rank1_local_layers is not None and rank1_local_layers > local_layers) else None)

    if gpus is not None and gpus not in (1, 2):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--gpus must be 1 or 2 (got {gpus}).")
    if slug in ("qwen35-122b-q8", "qwen4-35b-fp8", "qwen4-35b-bf16") and gpus is not None and gpus > 1:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"{slug} runs on 1 CUDA GPU (--gpus 1); tensor-parallel ranks are not supported for this model.",
        )
    if rank1_local_layers is not None and slug != "nemotron-3-super-120b-nvfp4":
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--rank1-local-layers is not supported for {slug}.",
        )
    if rank1_local_layers is not None and gpus is not None and gpus < 2:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "--rank1-local-layers requires 2 local GPUs (--gpus 2).",
        )

    eff = resolve_effective_local_layers(
        model,
        raw_local_layers,
        getattr(args, "local_layer_mask", None),
        rank1_local_layers,
    )
    local_layers = eff["local_layers"]
    local_layer_mask = eff["local_layer_mask"]
    backbone_layers = eff["backbone_layers"]
    remote_start_layer = eff["remote_start_layer"]
    remote_layers = eff["remote_moe_layers"]

    caps_w = model.get("capabilities") if isinstance(model.get("capabilities"), dict) else {}
    supports_ep2 = bool(caps_w.get("supports_ep2")) or slug in ("deepseek-v41-flash", "inkling2-small-nvfp4", "ergo-1.1t-mxfp4")
    ep_world_raw = getattr(args, "ep_world", None)
    if ep_world_raw is None and lock_defaults.get("ep_world") is not None and supports_ep2:
        ep_world = int(lock_defaults["ep_world"])
    else:
        ep_world = int(ep_world_raw or 1)
    if remote_quant is not None and (ep_world != 1 or rank1_local_layers is not None or not remote_layers):
        raise HybridAFDError("ERR_INVALID_ARGS", "Dual-quant worker requires EP=1, symmetric GPU placement, and remote experts.")
    if remote_quant is not None and gpus == 2 and slug != "nemotron-3-super-120b-bf16":
        raise HybridAFDError("ERR_INVALID_ARGS", f"Dual-quant worker with --gpus 2 is not supported for {slug}.")
    ep_rank = int(getattr(args, "ep_rank", 0) or 0)
    link_topo_raw = getattr(args, "link_topology", None)
    if link_topo_raw is None and lock_defaults.get("link_topology") in VALID_LINK_TOPOLOGIES:
        link_topology = str(lock_defaults["link_topology"])
    else:
        link_topology = str(link_topo_raw or "single_10gbe")
    ep_transport = str(getattr(args, "ep_transport", "auto") or "auto").strip().lower()
    rdma_gid_raw = getattr(args, "rdma_gid", "auto")
    rdma_peer = getattr(args, "rdma_peer", None)
    rdma_bind = getattr(args, "rdma_bind", None)
    rdma_port = int(getattr(args, "rdma_port", DEFAULT_RDMA_PORT) or DEFAULT_RDMA_PORT)
    rdma_devs = getattr(args, "rdma_devs", None)
    if link_topology not in VALID_LINK_TOPOLOGIES:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--link-topology must be one of {', '.join(VALID_LINK_TOPOLOGIES)} (got {link_topology!r}).",
        )
    if ep_transport not in VALID_EP_TRANSPORTS:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--ep-transport must be auto, rdma, or tcp (got {ep_transport!r}).",
        )
    engine_topology = _engine_link_topology(link_topology)
    is_dual_striped = (engine_topology == "dual_10gbe_striped")
    if ep_world not in (1, 2):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--ep-world must be 1 or 2 (got {ep_world}).")
    if ep_rank < 0 or ep_rank >= ep_world:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--ep-rank {ep_rank} out of range for --ep-world {ep_world}.")
    if is_dual_striped and ep_world != 2:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--link-topology {link_topology} requires --ep-world 2.")
    if ep_world == 2 and not supports_ep2:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--ep-world 2 is not supported for {slug}.",
        )
    use_ep_fabric = (ep_world == 2 and not is_dual_striped)
    rdma_gid = _normalize_rdma_gid(rdma_gid_raw) if (use_ep_fabric and ep_transport != "tcp") else "auto"
    if use_ep_fabric and not (1 <= rdma_port <= 65535):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--rdma-port must be in 1..65535 (got {rdma_port}).")
    if use_ep_fabric and ep_rank == 0 and not rdma_peer:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--ep-world 2 --ep-rank 0 ({link_topology}) requires `--rdma-peer <peer-ip>`.")
    if use_ep_fabric and ep_transport != "tcp" and rdma_devs is not None:
        devs = [d.strip() for d in str(rdma_devs).split(",") if d.strip()]
        if not devs or len(devs) > 4:
            raise HybridAFDError("ERR_INVALID_ARGS", f"--rdma-devs must list 1..4 devices (got {rdma_devs!r}).")
        if len(set(devs)) != len(devs):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--rdma-devs contains duplicate device names: {rdma_devs!r}.")

    dry_run = bool(getattr(args, "dry_run", False))
    strict = bool(getattr(args, "strict", False))
    unsafe_no_auth = bool(getattr(args, "unsafe_no_auth", False))
    allow_peer = getattr(args, "allow_peer", None)
    default_port = 29951 if slug == "minimax-m3-nvfp4" else DEFAULT_WORKER_PORT
    port = int(getattr(args, "port", None) or default_port)

    bind_ip = getattr(args, "bind", None) or lan_ip_fn()
    is_loopback = _is_loopback_ip(bind_ip)

    token = getattr(args, "token", None) or os.environ.get("HYBRIDAFD_TOKEN")
    token_generated = False
    if ep_world == 2 and not token and not unsafe_no_auth:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            "--ep-world 2 requires an explicit shared `--token` or `HYBRIDAFD_TOKEN` matching across both Mac Studio ranks (cannot auto-generate mismatched per-Mac tokens).",
            fix="Pass the same `HYBRIDAFD_TOKEN=<secret>` (or `--token <secret>`) on both Rank 0 and Rank 1, or `--unsafe-no-auth` on an isolated private LAN.",
        )
    if not token and not unsafe_no_auth:
        token = secrets.token_urlsafe(24)
        token_generated = True
    if not is_loopback and not token and not unsafe_no_auth:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Refusing non-loopback bind on {bind_ip} without shared-secret token.",
        )

    binary = resolve_worker_binary(model, getattr(args, "binary", None))
    weights_raw = getattr(args, "weights", None)
    if not weights_raw:
        raise HybridAFDError("ERR_INVALID_ARGS", "Missing required `--weights <dir>` argument.")
    weights_dir = Path(weights_raw).expanduser()

    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Binary check
    if not binary.exists():
        if not dry_run:
            raise HybridAFDError(
                "ERR_BINARY_MISSING",
                f"Metal worker binary not found: {binary}",
                fix="Build Apple Silicon workers with: `bash scripts/build_mac.sh`",
                details={"binary": str(binary)},
            )
        checks.append({"check": "binary", "status": "WARN", "detail": f"not built yet ({binary})"})
        warnings.append(f"Worker binary missing ({binary}); run `bash scripts/build_mac.sh`.")
    else:
        checks.append({"check": "binary", "status": "PASS", "detail": str(binary)})

    # 2. Weights check
    if weights_dir.exists():
        wval = validate_local_weights(weights_dir, model, "mac")
        if remote_quant is not None:
            rq_id = {"mxfp4": 0, "nvfp4": 1, "fp8": 2, "bf16": 3, "fp8_pt": 4}.get(remote_quant, 1)
            _, _, spec = expert_contract.identity_with_spec(weights_dir, rq_id)
            arch = model.get("architecture") or {}
            exp_layers = arch.get("total_backbone_layers") or model.get("layers")
            exp_experts = arch.get("num_experts")
            exp_topk = arch.get("num_experts_per_tok")
            exp_vocab = arch.get("vocab_size")
            if ((exp_layers is not None and spec["num_layers"] != exp_layers)
                    or (exp_experts is not None and spec["num_experts"] != exp_experts)
                    or (exp_topk is not None and spec["topk"] is not None and spec["topk"] != exp_topk)
                    or (exp_vocab is not None and spec["vocabulary"] != exp_vocab)):
                raise HybridAFDError(
                    "ERR_WEIGHTS_MISMATCH",
                    f"Checkpoint geometry does not match {slug} (layers={spec['num_layers']}, experts={spec['num_experts']}, topk={spec['topk']}, vocab={spec['vocabulary']}).",
                    fix=f"Point --weights at the full checkpoint matching {slug}.",
                )
        checks.append({"check": "weights", "status": "PASS", "detail": f"{wval['shard_count']} shards ({wval['total_gib']:.1f} GiB)"})
    else:
        if not dry_run:
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"Weights directory not found: {weights_dir}",
                fix=f"Run `./hybridafd download --model {slug} --role mac --local-layers {local_layers} --dir {weights_dir}`",
            )
        checks.append({"check": "weights", "status": "WARN", "detail": f"missing in dry-run ({weights_dir})"})
        warnings.append(f"Weights directory not found: {weights_dir}")

    # 3. Local macOS hardware & wired memory checks (exact remote MoE layer math; EP=2 shards experts 50/50 per Mac!)
    mac = mac_probe_fn()
    mac_per_layer = float(model.get("mac_per_layer_gib", model["per_layer_gib"]))
    mac_scratch = mac_feasibility_scratch_gib()
    est_mac_gib = round((remote_layers * mac_per_layer / float(ep_world)) + mac_scratch, 1)
    if mac.get("os") == "Darwin":
        wlim = mac.get("wired_limit_mb")
        if wlim is not None and wlim != 0:
            if not dry_run:
                raise HybridAFDError(
                    "ERR_WIRED_LIMIT",
                    f"macOS iogpu.wired_limit_mb is {wlim} (must be 0 for zero-swap Metal residency).",
                    details={"wired_limit_mb": wlim},
                )
            warnings.append(f"iogpu.wired_limit_mb={wlim} (run `sudo sysctl iogpu.wired_limit_mb=0`).")
            checks.append({"check": "wired_limit", "status": "WARN", "detail": f"iogpu.wired_limit_mb={wlim}"})
        else:
            checks.append({"check": "wired_limit", "status": "PASS", "detail": "iogpu.wired_limit_mb=0"})

        ram_gib = float(mac.get("ram_gib") or 0.0)
        if ram_gib > 0:
            wcap = mac_wired_cap_gib(ram_gib)
            if est_mac_gib > wcap + 0.05:
                if not dry_run:
                    raise HybridAFDError(
                        "ERR_MAC_MEMORY_CAP",
                        f"Estimated remote footprint ({est_mac_gib:.1f} GiB for {remote_layers} MoE layers) exceeds safe wired cap ({wcap:.0f} GiB on {ram_gib:.0f} GiB Mac).",
                        details={"est_mac_gib": est_mac_gib, "wired_cap_gib": wcap, "ram_gib": ram_gib, "remote_layers": remote_layers},
                    )
                warnings.append(f"Remote footprint {est_mac_gib:.1f} GiB exceeds wired cap {wcap:.0f} GiB.")
                checks.append({"check": "mac_memory", "status": "WARN", "detail": f"{est_mac_gib:.1f} / {wcap:.0f} GiB wired cap"})
            else:
                checks.append({"check": "mac_memory", "status": "PASS", "detail": f"{est_mac_gib:.1f} / {wcap:.0f} GiB wired cap"})

        swap_mb = float(mac.get("swap_used_mb") or 0.0)
        if swap_mb > 0.0:
            msg = f"macOS swap is active ({swap_mb:.0f} MB used); close heavy apps to maintain 0 MB swap."
            warnings.append(msg)
            checks.append({"check": "swap", "status": "WARN", "detail": msg})
        else:
            checks.append({"check": "swap", "status": "PASS", "detail": "0 MB swap"})

    # 4. Per-chip Autotuning table check (soft WARN if missing)
    qfam = model.get("quant_family", "mxfp4")
    explicit_tuning = getattr(args, "tuning", None)
    if explicit_tuning:
        tuning_path: Path | None = Path(explicit_tuning).expanduser()
    else:
        cand = REPO_ROOT / "tuning" / f"{mac.get('chip_slug', 'apple_silicon')}_{qfam}.json"
        tuning_path = cand if cand.exists() else None
    if tuning_path is None or not tuning_path.exists():
        msg = f"No per-chip Autotuning table found for {mac.get('chip_slug')}/{qfam}; using built-in defaults (run `./hybridafd tune --quant {qfam}`)."
        warnings.append(msg)
        checks.append({"check": "autotuning", "status": "WARN", "detail": msg})
    else:
        try:
            _tdoc = json.loads(tuning_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                f"Invalid Autotuning JSON {tuning_path}: {exc}",
                fix=f"Re-generate with `./hybridafd tune --quant {qfam}`.",
            ) from exc
        _sv = _tdoc.get("schema") if isinstance(_tdoc, dict) else None
        if _sv != TUNING_SCHEMA:
            raise HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                f"Unsupported or missing Autotuning schema in {tuning_path}: expected {TUNING_SCHEMA!r}, got {_sv!r}.",
                fix=f"Upgrade or re-generate the tuning table with `./hybridafd tune --quant {qfam}`.",
            )
        checks.append({"check": "autotuning", "status": "PASS", "detail": str(tuning_path)})

    if strict and warnings:
        raise HybridAFDError(
            "ERR_STRICT_WARNING",
            f"--strict escalated {len(warnings)} warning(s) to failure: {warnings[0]}",
            details={"warnings": warnings, "checks": checks},
        )

    argv = build_worker_argv(
        model,
        binary=binary,
        weights_dir=weights_dir,
        local_layers=remote_start_layer,
        local_layer_mask=local_layer_mask,
        bind_ip=bind_ip,
        port=port,
        allow_peer=allow_peer,
        unsafe_no_auth=unsafe_no_auth,
        tuning_path=tuning_path,
        ep_world=ep_world,
        ep_rank=ep_rank,
        link_topology=link_topology,
        ep_transport=ep_transport,
        rdma_gid=rdma_gid,
        rdma_peer=rdma_peer,
        rdma_bind=rdma_bind,
        rdma_port=rdma_port,
        rdma_devs=rdma_devs,
        direct_hf=bool(getattr(args, "direct_hf", False)),
    )

    # Minimal, clean copy-paste 1-liner for the Linux GPU box (token via env var, NO SSH!)
    tok_prefix = f"HYBRIDAFD_TOKEN={token} " if token else ""
    rank1_flag = (
        f" --rank1-local-layers {rank1_local_layers}"
        if rank1_local_layers is not None and rank1_local_layers > local_layers
        else ""
    )
    default_gpus_w = int(caps_w.get("default_gpus") or 1)
    prepared_layout_w = str(caps_w.get("prepared_gpu_layout") or "")
    gpus_flag = (
        f" --gpus {gpus}"
        if (gpus is not None and (gpus > 1 or (default_gpus_w > 1 and gpus == 1)))
        else ""
    )
    drafter = model.get("drafter")
    has_ext_drafter = isinstance(drafter, dict) and not bool(drafter.get("bundled", False)) and bool(drafter.get("repo"))
    drafter_flag = f" --drafter /srv/models/{slug}-drafter" if has_ext_drafter else ""
    serve_weights = f"/srv/models/{slug}-gpu-prepared" if (prepared_layout_w in ("dsv41", "ergo") or slug == "deepseek-v41-flash") else f"/srv/models/{slug}-gpu"
    if is_dual_striped:
        topo_flag = f" --link-topology {link_topology} --worker-peer1 <RANK1_MAC_IP>:{DEFAULT_WORKER_PORT}"
    elif link_topology in ("single_40g_usb4", "single_25gbe", "single_100gbe"):
        topo_flag = f" --link-topology {link_topology}"
    else:
        topo_flag = ""
    layer_flag = f"--local-layer-mask {local_layer_mask}" if local_layer_mask else f"--local-layers {local_layers}{rank1_flag}"
    serve_cmd = (
        f"{tok_prefix}./hybridafd serve --model {slug} --weights {serve_weights} "
        f"{layer_flag}{gpus_flag}{drafter_flag} --worker {bind_ip}:{port}{topo_flag}"
    )
    if remote_quant is not None:
        serve_cmd += f" --remote-quant {remote_quant}"

    payload: dict[str, Any] = {
        "ok": True,
        "mode": "dry_run" if dry_run else "running",
        "model": slug,
        "local_quant": local_quant,
        "remote_quant": qfam,
        "experimental": remote_quant is not None,
        "dual_quant": remote_quant is not None,
        "local_layers": local_layers,
        "local_layer_mask": local_layer_mask,
        "rank1_local_layers": rank1_local_layers,
        "remote_start_layer": remote_start_layer,
        "gpus": gpus,
        "remote_layers": remote_layers,
        "backbone_layers": backbone_layers,
        "est_mac_gib": est_mac_gib,
        "bind": f"{bind_ip}:{port}",
        "transport": "tcp",
        "wire_format": "bf16",
        "auth": "token (env: HYBRIDAFD_TOKEN)" if token else "none (unsafe)",
        "token_generated": token_generated,
        "allow_peer": allow_peer,
        "ep_world": ep_world,
        "ep_rank": ep_rank,
        "link_topology": link_topology,
        "engine_link_topology": engine_topology,
        "ep_transport": ep_transport if use_ep_fabric else None,
        "rdma_gid": rdma_gid if (use_ep_fabric and ep_transport != "tcp") else None,
        "rdma_peer": rdma_peer if use_ep_fabric else None,
        "rdma_bind": rdma_bind if use_ep_fabric else None,
        "rdma_port": rdma_port if use_ep_fabric else None,
        "rdma_devs": rdma_devs if (use_ep_fabric and ep_transport != "tcp") else None,
        "checks": checks,
        "warnings": warnings,
        "command": argv,
        "gpu_serve_command": serve_cmd,
    }
    if token_generated:
        payload["token"] = token

    if dry_run:
        return payload

    if not getattr(args, "json", False):
        print(format_worker_human(payload), flush=True)
        payload["_banner_printed"] = True

    env = os.environ.copy()
    if token:
        env["HYBRIDAFD_TOKEN"] = token
    if run_fn is subprocess.run and not getattr(args, "json", False):
        os.execvpe(argv[0], argv, env)
    proc = run_fn(argv, env=env, check=False)
    payload["returncode"] = getattr(proc, "returncode", 0)
    return payload


def format_worker_human(payload: dict[str, Any]) -> str:
    prefix = "[dry-run] " if payload.get("mode") == "dry_run" else ""
    if payload.get("probe_only"):
        lines = [
            f"{prefix}HybridAFD Mac Worker — PROBE-ONLY (weightless, 0.0 GiB model memory, zero Metal pipelines)",
            f"  Bind      : {payload['bind']} (TCP-only, auth={payload['auth']})",
        ]
        if payload.get("token_generated"):
            lines.append(f"  Token     : {payload['token']}  (generated for this session; passed via HYBRIDAFD_TOKEN)")
        if payload.get("allow_peer"):
            lines.append(f"  AllowPeer : {payload['allow_peer']}")
        for c in payload.get("checks", []):
            lines.append(f"  [{c['status']:4s}] {c['check']}: {c['detail']}")
        lines.extend([
            "",
            "Cluster probe target (note: `./hybridafd serve` refuses `AFD_CAP_PROBE_ONLY` workers):",
            f"  {payload.get('probe_target_hint', payload['bind'])}",
        ])
        return "\n".join(lines)

    start_layer = int(payload.get("remote_start_layer", payload["local_layers"]))
    end_layer = int(payload.get("backbone_layers") or (start_layer + payload["remote_layers"])) - 1
    lines = [
        f"{prefix}HybridAFD Mac Worker — {payload['model']} (backbone {start_layer}..{end_layer}, {payload['remote_layers']} remote MoE layers)",
        f"  Bind      : {payload['bind']} (TCP-only, BF16 default, auth={payload['auth']})",
    ]
    if payload.get("token_generated"):
        lines.append(f"  Token     : {payload['token']}  (generated for this session; passed via HYBRIDAFD_TOKEN)")
    if payload.get("allow_peer"):
        lines.append(f"  AllowPeer : {payload['allow_peer']}")
    for c in payload.get("checks", []):
        lines.append(f"  [{c['status']:4s}] {c['check']}: {c['detail']}")
    lines.extend([
        "",
        "Run this on your Linux GPU host:",
        f"  {payload['gpu_serve_command']}",
    ])
    return "\n".join(lines)
