# SPDX-License-Identifier: Apache-2.0
"""Linux GPU CUDA coordinator launcher (`./hybridafd serve`).

Zero SSH. Runs local CUDA/VRAM/weights sanity checks plus a live TCP handshake
probe (`AFD_OP_HELLO` + `AFD_OP_MODEL_INFO` + `AFD_OP_PING` RTT) against the
running Mac worker, enforces hard FAILs vs soft WARNs (`--strict`), defaults to
loopback `127.0.0.1` + lossless BF16 wire, passes
secrets via environment variables (never `ps`-visible argv), and refuses
unauthenticated non-loopback binds unless `--unsafe-no-auth` is passed.
"""
from __future__ import annotations

import ipaddress
import json
import os
import platform as _platform
import signal
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from cli import expert_contract
from cli.catalog import (
    Catalog,
    REPO_ROOT,
    model_backbone_layers,
    resolve_effective_local_layers,
)
from cli.download_cmd import validate_drafter_weights, validate_local_weights
from cli.errors import HybridAFDError
from cli.plan_cmd import compute_standalone_memory_budget, mac_wired_cap_gib
from cli.ports import (
    DEFAULT_API_PORT,
    DEFAULT_TP_PORT,
    DEFAULT_WORKER_PORT,
    default_stats_port,
)
from cli.worker_cmd import probe_mac_local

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


def _engine_link_topology(link_topology: str) -> str:
    """Map user-facing link topology label onto the engine wire protocol topology."""
    if link_topology in ("dual_10gbe_striped", "dual_25gbe_striped", "dual_100gbe_striped", "dual_40g_usb4"):
        return "dual_10gbe_striped"
    return "single_10gbe"

AFD_PROTO_VERSION = 1
AFD_WIRE_MAGIC = 0x41464431  # "AFD1" (universal FP4/MXFP4)
AFD_WIRE_MAGIC_AFFINE = 0x41464432  # "AFD2" (affine quantized)
AFD_WIRE_MAGIC_EP_EXT = 0x41464433  # "AFD3" (extended EP/FP4)

WIRE_MAGIC_BY_NAME: dict[str, int] = {
    "AFD1": AFD_WIRE_MAGIC,
    "AFD2": AFD_WIRE_MAGIC_AFFINE,
    "AFD3": AFD_WIRE_MAGIC_EP_EXT,
}
CUDA_TUNING_ARCHES: tuple[str, ...] = ("sm_120", "sm_121")

CAPABILITY_KEY_TYPES: dict[str, tuple[type, ...]] = {
    "coordinator_binary": (str,),
    "wire_magic": (str,),
    "afd_inproc": (bool,),
    "default_gpus": (int,),
    "max_gpus": (int,),
    "supports_multihost_tp2": (bool,),
    "multihost_tp2_rank1_binary": (str,),
    "supports_rank1_local_layers": (bool,),
    "tp_rank_env_prefix": (str,),
    "supports_dual_striped": (bool,),
    "default_worker_port": (int,),
    "stats_sidecar": (bool,),
    "prepared_gpu_layout": (str,),
    "cuda_tuning_quant": (str,),
    "default_dspark_block": (int,),
    "default_dspark_policy": (str,),
    "engram_offload": (bool,),
    "engram_offload_from_lock": (bool,),
    "engram_mode_env": (str,),
    "ple_offload": (bool,),
    "afd_worker_env": (bool,),
    "auto_drafter_file": (str,),
    "drafter_dir_env": (str,),
    "default_env": (dict,),
    "allow_remote_mxfp8_env": (bool,),
    "no_drafts_env": (dict,),
    "standalone_mac_binary": (str,),
    "supports_ep2": (bool,),
    "has_vision": (bool,),
    "expected_chat_template_sha256": (str,),
}


def validate_model_capabilities(slug: str, caps: dict[str, Any]) -> None:
    """Fail closed on unknown capability keys or mismatched value types."""
    for key, val in caps.items():
        if key not in CAPABILITY_KEY_TYPES:
            raise HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                f"Unknown capability key {key!r} on model {slug!r} in models/catalog.json.",
                fix="Remove or fix the misspelled key under models[*].capabilities.",
            )
        allowed = CAPABILITY_KEY_TYPES[key]
        # bool is a subclass of int in Python; reject bool for int-only fields.
        if allowed == (int,) and isinstance(val, bool):
            raise HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                f"Capability {key!r} on model {slug!r} must be int, not bool.",
            )
        if not isinstance(val, allowed):
            raise HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                f"Capability {key!r} on model {slug!r} has invalid type {type(val).__name__}.",
            )
        if key == "wire_magic" and val not in WIRE_MAGIC_BY_NAME:
            raise HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                f"Capability wire_magic={val!r} on model {slug!r} must be one of {sorted(WIRE_MAGIC_BY_NAME)}.",
            )
        if key in ("default_env", "no_drafts_env"):
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in val.items()):
                raise HybridAFDError(
                    "ERR_CONFIG_NOT_FOUND",
                    f"Capability {key!r} on model {slug!r} must map str -> str.",
                )


def _model_caps(model: dict[str, Any]) -> dict[str, Any]:
    """Return validated declarative `capabilities` metadata for a catalog model (empty dict if omitted)."""
    caps = model.get("capabilities")
    if caps is None:
        return {}
    if not isinstance(caps, dict):
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Model {model.get('slug', '<unknown>')!r} capabilities must be a JSON object.",
        )
    validate_model_capabilities(str(model.get("slug", "<unknown>")), caps)
    return caps

AFD_OP_HEALTH = 1
AFD_OP_MOE_REQ = 2
AFD_OP_MOE_RESP = 3
AFD_OP_PING = 4
AFD_OP_RESET_STATS = 5
AFD_OP_MODEL_INFO = 6
AFD_OP_WORKER_INFO = 7
AFD_OP_HELLO = 8
AFD_OP_BENCH_PROBE = 9
AFD_OP_TUNING_DIGEST = 10
AFD_OP_EXPERT_CONTRACT = 11
AFD_OP_ERR = 0xFFFF

AFD_STATUS_OK = 0
AFD_STATUS_UNAUTHORIZED = 1
AFD_STATUS_INVALID_REQ = 2
AFD_STATUS_INTERNAL_ERR = 3
AFD_STATUS_BUSY = 4

AFD_CAP_NONE = 0x00000000
AFD_CAP_FP8_WIRE = 0x00000001
AFD_CAP_GROUPED_PREFILL = 0x00000002
AFD_CAP_PINGPONG = 0x00000004
AFD_CAP_WORKER_INFO = 0x00000008
AFD_CAP_AUTH_REQUIRED = 0x00000010
AFD_CAP_DUAL_STRIPED = 0x00000020
AFD_CAP_BENCH_PROBE = 0x00000040
AFD_CAP_TUNING_DIGEST = 0x00000080
AFD_CAP_PROBE_ONLY = 0x00000100
AFD_CAP_EXPERT_CONTRACT = 0x00000200

AFD_QUANT_NAME_TO_ID = {
    "mxfp4": 0,
    "nvfp4": 1,
    "fp8": 2,
    "fp8b128": 2,
    "bf16": 3,
    "fp8_pt": 4,
    "fp8-per-tensor": 4,
    "fp8_per_tensor": 4,
}
AFD_QUANT_ID_TO_NAME = {
    0: "mxfp4",
    1: "nvfp4",
    2: "fp8",
    3: "bf16",
    4: "fp8_pt",
}

AFD_MAX_BENCH_PROBE_BYTES = 4 * 1024 * 1024
AFD_PROBE_IDLE_WINDOW_NS = 5_000_000_000

HDR_FMT = "<IHHII"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 16 bytes
HELLO_RESP_FMT = "<II"
HELLO_RESP_SIZE = struct.calcsize(HELLO_RESP_FMT)  # 8 bytes
MODEL_INFO_FMT = "<8I"
MODEL_INFO_SIZE = struct.calcsize(MODEL_INFO_FMT)  # 32 bytes
BENCH_PROBE_REQ_FMT = "<4I"
BENCH_PROBE_REQ_SIZE = struct.calcsize(BENCH_PROBE_REQ_FMT)  # 16 bytes
BENCH_PROBE_RESP_FMT = "<IIQ"
BENCH_PROBE_RESP_SIZE = struct.calcsize(BENCH_PROBE_RESP_FMT)  # 16 bytes


def _is_loopback(host: str) -> bool:
    norm = (host or "").strip()
    if norm.startswith("[") and norm.endswith("]"):
        norm = norm[1:-1]
    norm_l = norm.lower()
    if norm_l.endswith("."):
        norm_l = norm_l[:-1]
    if norm_l in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(norm_l).is_loopback
    except ValueError:
        return False


def _is_wsl2() -> bool:
    """Detect an actual WSL2 environment (never false-positive on native Linux `/mnt/...`)."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        pv = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in pv or "wsl" in pv
    except OSError:
        return False


def _validate_dsv41_gpu_layout(weights_dir: Path, local_layers: int) -> None:
    """Validate prepared DeepSeek-V4.1-Flash GPU checkpoint files required by hybrid_afd_engine.cu."""
    required: list[str] = [
        "model-top.safetensors",
        "model-upper-nonrouted.safetensors",
    ]
    if local_layers > 0:
        required.append("model-layer-00.safetensors")
        if local_layers > 1:
            required.append(f"model-layer-{local_layers - 1:02d}.safetensors")
    if os.environ.get("AFD_SKIP_ENGRAM") != "1":
        required.extend(["engram-token-map.bin", "engram-l1-r0of1.bin", "engram-l14-r0of1.bin"])

    missing = [fn for fn in required if not (weights_dir / fn).exists()]
    if missing:
        raw_shards = list(weights_dir.glob("model-*-of-*.safetensors"))
        raw_hint = " (detected raw Hugging Face shards — prepare GPU layout first)" if raw_shards else ""
        dst_hint = f"{weights_dir}-prepared"
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"DeepSeek-V4.1-Flash GPU checkpoint in {weights_dir} is missing required prepared files: {', '.join(missing)}{raw_hint}.",
            fix=(
                f"Run:\n"
                f"  1) python3 slicer/prepare_dsv41_gpu.py --src {weights_dir} --dst {dst_hint} --local-layers {local_layers}\n"
                f"  2) .build/bin/tf-dsv41-engram-pack pack {weights_dir} {dst_hint}\n"
                f"  3) .build/bin/tf-dsv41-token-map --tokenizer {weights_dir}/tokenizer.json --config {weights_dir}/config.json --output {dst_hint}/engram-token-map.bin"
            ),
            details={"weights_dir": str(weights_dir), "missing": missing, "local_layers": local_layers},
        )


def _validate_ergo_gpu_layout(weights_dir: Path, local_layers: int) -> None:
    """Validate prepared Amazon Ergo 1.1T GPU checkpoint files required by ergo_afd_engine.cu."""
    required: list[str] = [
        "model-top.safetensors",
        "model-upper-nonrouted.safetensors",
    ]
    if local_layers > 0:
        required.append("model-layer-00.safetensors")
        if local_layers > 1:
            required.append(f"model-layer-{local_layers - 1:02d}.safetensors")

    missing = [fn for fn in required if not (weights_dir / fn).exists()]
    if missing:
        raw_shards = list(weights_dir.glob("model-*-of-*.safetensors"))
        raw_hint = " (detected raw Hugging Face shards — prepare GPU layout first)" if raw_shards else ""
        dst_hint = f"{weights_dir}-prepared"
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"Amazon Ergo GPU checkpoint in {weights_dir} is missing required prepared files: {', '.join(missing)}{raw_hint}.",
            fix=(
                f"Run:\n"
                f"  python3 slicer/prepare_ergo.py --src {weights_dir} --out {dst_hint} --role gpu --start-layer {local_layers}"
            ),
            details={"weights_dir": str(weights_dir), "missing": missing, "local_layers": local_layers},
        )


PREPARED_GPU_LAYOUT_VALIDATORS: dict[str, Any] = {
    "dsv41": _validate_dsv41_gpu_layout,
    "ergo": _validate_ergo_gpu_layout,
}


def _pick_nccl_comm_id(dry_run: bool) -> str:
    """Return NCCL_COMM_ID from env, or pick an available loopback port pair (p, p+1)."""
    existing = os.environ.get("NCCL_COMM_ID")
    if existing:
        return existing
    if dry_run:
        return "127.0.0.1:29741"
    for candidate in range(29741, 29840, 2):
        s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s1.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s1.bind(("127.0.0.1", candidate))
            s2.bind(("127.0.0.1", candidate + 1))
            return f"127.0.0.1:{candidate}"
        except OSError:
            continue
        finally:
            s1.close()
            s2.close()
    return "127.0.0.1:29741"


def _resolve_tp2_devices() -> tuple[str, str]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        devs = [d.strip() for d in vis.split(",") if d.strip()]
        if len(devs) >= 2:
            return devs[0], devs[1]
    return "0", "1"


def _run_two_rank_processes(
    rank1_argv: list[str],
    rank1_env: dict[str, str],
    rank0_argv: list[str],
    rank0_env: dict[str, str],
) -> int:
    """Spawn rank 1 then rank 0 for TP=2 hybridafd-server, forward signals, and tear down both cleanly."""
    procs: list[subprocess.Popen[Any]] = []
    stop_signal: list[int] = []

    def _terminate_all(signum: int = signal.SIGTERM) -> None:
        for p in procs:
            if p.poll() is None:
                try:
                    p.send_signal(signum)
                except OSError:
                    pass

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: Any) -> None:
        stop_signal.append(signum)
        _terminate_all(signum)

    # Install signal handlers BEFORE spawning rank 1 so Ctrl-C / SIGTERM during startup never orphans rank 1.
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        p1 = subprocess.Popen(rank1_argv, env=rank1_env)
        procs.append(p1)
        # Wait briefly for rank 1 to initialize NCCL before launching rank 0, waking early on exit/signal.
        start_deadline = time.time() + 0.25
        while time.time() < start_deadline:
            if stop_signal or p1.poll() is not None:
                break
            time.sleep(0.02)

        p0: subprocess.Popen[Any] | None = None
        if not stop_signal and p1.poll() is None:
            p0 = subprocess.Popen(rank0_argv, env=rank0_env)
            procs.append(p0)
            while True:
                if stop_signal or p0.poll() is not None or p1.poll() is not None:
                    break
                time.sleep(0.1)

        # Escalate to SIGTERM then SIGKILL so neither rank can hang after SIGINT or peer crash.
        _terminate_all(signal.SIGTERM)
        deadline = time.time() + 5.0
        for p in procs:
            rem = max(0.1, deadline - time.time())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if p0 is not None and p0.returncode not in (None, 0):
            return int(p0.returncode)
        if p1.returncode not in (None, 0):
            return int(p1.returncode)
        return (128 + stop_signal[0]) if stop_signal else 0
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


def _wire_magic_for_model(model: dict[str, Any]) -> int:
    raw_magic = _model_caps(model).get("wire_magic")
    if isinstance(raw_magic, int) and not isinstance(raw_magic, bool):
        return raw_magic
    if isinstance(raw_magic, str) and raw_magic.strip():
        key = raw_magic.strip().upper()
        if key in WIRE_MAGIC_BY_NAME:
            return WIRE_MAGIC_BY_NAME[key]
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Unknown wire_magic capability {raw_magic!r} for model '{model.get('slug', 'unknown')}'.",
        )
    qfam = model.get("quant_family", "mxfp4")
    if qfam == "affine8":
        return AFD_WIRE_MAGIC_AFFINE
    if qfam in ("affine4", "fp8", "bf16"):
        return AFD_WIRE_MAGIC_EP_EXT
    return AFD_WIRE_MAGIC


def _validate_worker_model(mi: dict[str, Any], model: dict[str, Any], expected: str | None, rank: int) -> None:
    fields = ("hidden_dim", "inter_dim", "num_experts", "topk", "total_layers", "fp4_mode", "cap_flags", "wire_version")
    if (not isinstance(mi, dict) or any(type(mi.get(k)) is not int or not 0 <= mi[k] <= 0xFFFFFFFF for k in fields)
            or mi["wire_version"] != AFD_PROTO_VERSION or mi["cap_flags"] & AFD_CAP_PROBE_ONLY
            or any(mi[k] == 0 for k in fields[:5]) or mi["topk"] > mi["num_experts"]):
        raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Rank {rank} returned incomplete or invalid model information.")
    arch = model.get("architecture") or {}
    geometry = {
        "hidden_dim": arch.get("moe_latent_size") or arch.get("hidden_size"),
        "inter_dim": arch.get("moe_intermediate_size"), "num_experts": arch.get("num_experts"),
        "topk": arch.get("num_experts_per_tok"), "total_layers": model_backbone_layers(model),
    }
    for key, value in geometry.items():
        if value is not None and mi[key] != value:
            raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Rank {rank} {key} mismatch for {model['slug']} ({mi[key]} vs {value}).")
    if expected is not None and mi["fp4_mode"] != AFD_QUANT_NAME_TO_ID[expected]:
        actual = AFD_QUANT_ID_TO_NAME.get(mi["fp4_mode"], "unknown")
        fix = f"Restart the Mac worker with the matching {expected} checkpoint."
        if expert_contract.supports_pair(model["slug"], expected, actual):
            fix += f" To request experimental dual-quant explicitly, use --remote-quant {actual}."
        raise HybridAFDError("ERR_WORKER_UNREACHABLE",
                             f"Rank {rank} worker quantization mismatch ({actual} vs {expected}). Refusing silent precision change.",
                             fix=fix, details={"expected_remote_quant": expected, "worker_quant": actual, "rank": rank})


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Peer closed TCP connection during AFD handshake.")
        buf.extend(chunk)
    return bytes(buf)


def probe_worker_tcp(
    host: str,
    port: int,
    *,
    magic: int,
    token: str | None = None,
    timeout_s: float = 5.0,
    allow_probe_only: bool = False,
) -> dict[str, Any]:
    """Perform live TCP handshake against a running Mac worker:
    1. `AFD_OP_HELLO` (shared-secret token auth)
    2. `AFD_OP_MODEL_INFO` (verify remote model dimensions & layers)
    3. `AFD_OP_PING` (measure wire RTT in ms)
    """
    try:
        sock = socket.create_connection((host, port), timeout=timeout_s)
    except OSError as exc:
        raise HybridAFDError(
            "ERR_WORKER_UNREACHABLE",
            f"Cannot connect to Mac worker at {host}:{port}: {exc}",
            details={"worker": f"{host}:{port}"},
        ) from exc

    try:
        sock.settimeout(timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        # 1. AFD_OP_HELLO
        tok_bytes = (token or "").encode("utf-8")
        hdr = struct.pack(HDR_FMT, magic, AFD_OP_HELLO, 0, 1, len(tok_bytes))
        sock.sendall(hdr + tok_bytes)
        rmagic, rop, _rflags, _rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(sock, HDR_SIZE))
        if rmagic != magic or rop != AFD_OP_HELLO or _rflags or _rseq != 1 or rlen != HELLO_RESP_SIZE:
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Protocol mismatch on AFD_OP_HELLO from {host}:{port} (magic=0x{rmagic:08x}, op={rop}).",
                details={"expected_magic": hex(magic), "got_magic": hex(rmagic), "op": rop},
            )
        hello_body = _recv_exact(sock, rlen)
        status, wire_ver = struct.unpack(HELLO_RESP_FMT, hello_body[:HELLO_RESP_SIZE])
        if status != 0:
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Mac worker rejected AFD_OP_HELLO authentication (status={status}). Check `HYBRIDAFD_TOKEN` / `--token`.",
                details={"status": status, "wire_version": wire_ver},
            )
        if wire_ver != AFD_PROTO_VERSION:
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Mac worker speaks AFD protocol v{wire_ver}, coordinator requires v{AFD_PROTO_VERSION} — upgrade both hosts to matching HybridAFD release",
                details={"worker_wire_version": wire_ver, "required_wire_version": AFD_PROTO_VERSION},
            )

        # 2. AFD_OP_MODEL_INFO (mandatory protocol + geometry handshake)
        sock.sendall(struct.pack(HDR_FMT, magic, AFD_OP_MODEL_INFO, 0, 2, 0))
        rmagic, rop, _rflags, _rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(sock, HDR_SIZE))
        if rmagic != magic or rop != AFD_OP_MODEL_INFO or _rflags or _rseq != 2 or rlen != MODEL_INFO_SIZE:
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Protocol mismatch on AFD_OP_MODEL_INFO from {host}:{port} (magic=0x{rmagic:08x}, op={rop}, len={rlen}).",
                details={"expected_magic": hex(magic), "got_magic": hex(rmagic), "op": rop, "len": rlen},
            )
        body = _recv_exact(sock, rlen)
        hd, idim, nexp, topk, tlayers, fp4m, caps, mi_wire_ver = struct.unpack(MODEL_INFO_FMT, body[:MODEL_INFO_SIZE])
        if mi_wire_ver != AFD_PROTO_VERSION:
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Mac worker speaks AFD protocol v{mi_wire_ver}, coordinator requires v{AFD_PROTO_VERSION} — upgrade both hosts to matching HybridAFD release",
                details={"worker_wire_version": mi_wire_ver, "required_wire_version": AFD_PROTO_VERSION},
            )
        model_info: dict[str, Any] = {
            "hidden_dim": hd,
            "inter_dim": idim,
            "num_experts": nexp,
            "topk": topk,
            "total_layers": tlayers,
            "fp4_mode": fp4m,
            "cap_flags": caps,
            "wire_version": mi_wire_ver,
            "probe_only": bool(caps & AFD_CAP_PROBE_ONLY),
        }
        if not allow_probe_only and (caps & AFD_CAP_PROBE_ONLY):
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Mac worker at {host}:{port} is running in weightless `--probe-only` mode (AFD_CAP_PROBE_ONLY=0x100); refusing to launch coordinator.",
                fix="Restart the Mac worker with `./hybridafd worker --model <slug> --weights <dir>` (without `--probe-only`) before running `./hybridafd serve`.",
                details={"worker": f"{host}:{port}", "probe_only": True, "cap_flags": caps},
            )

        # 3. AFD_OP_PING RTT (average of 3 pings)
        rtts_ms: list[float] = []
        for seq in (3, 4, 5):
            t0 = time.perf_counter()
            sock.sendall(struct.pack(HDR_FMT, magic, AFD_OP_PING, 0, seq, 0))
            rmagic, rop, _rflags, _rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(sock, HDR_SIZE))
            t1 = time.perf_counter()
            if rmagic != magic or rop != AFD_OP_PING or _rflags or _rseq != seq or rlen != 0:
                raise HybridAFDError(
                    "ERR_WORKER_UNREACHABLE",
                    f"Unexpected reply to AFD_OP_PING from {host}:{port} (op={rop}).",
                )
            rtts_ms.append((t1 - t0) * 1000.0)

        if caps & AFD_CAP_EXPERT_CONTRACT and magic == AFD_WIRE_MAGIC_EP_EXT:
            op = AFD_OP_EXPERT_CONTRACT
            sock.sendall(struct.pack(HDR_FMT, magic, op, 0, 6, 0))
            response = struct.unpack(HDR_FMT, _recv_exact(sock, HDR_SIZE))
            if response != (magic, op, 0, 6, expert_contract.EVIDENCE.size):
                raise HybridAFDError("ERR_WORKER_UNREACHABLE", "Invalid expert contract response header.")
            model_info["expert_contract"] = expert_contract.decode(_recv_exact(sock, expert_contract.EVIDENCE.size))

        return {
            "reachable": True,
            "wire_version": wire_ver,
            "model_info": model_info,
            "rtt_ms": round(sum(rtts_ms) / len(rtts_ms), 3),
            "rtt_min_ms": round(min(rtts_ms), 3),
        }
    except HybridAFDError:
        raise
    except (OSError, EOFError, struct.error) as exc:
        raise HybridAFDError(
            "ERR_WORKER_UNREACHABLE",
            f"AFD TCP handshake with {host}:{port} failed: {exc}",
            details={"worker": f"{host}:{port}"},
        ) from exc
    finally:
        sock.close()


def probe_gpu_local(*, run_fn: Any = subprocess.run) -> dict[str, Any]:
    """Probe local NVIDIA GPUs via `nvidia-smi` (zero SSH)."""
    info: dict[str, Any] = {
        "driver_ok": False,
        "gpus": 0,
        "total_vram_gib": 0.0,
        "arch": None,
        "names": [],
        "link_gbps": None,
    }
    try:
        r = run_fn(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            names: list[str] = []
            total_mib = 0.0
            caps: list[str] = []
            for line in r.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    names.append(parts[0])
                    try:
                        total_mib += float(parts[1])
                    except ValueError:
                        pass
                    caps.append(parts[2])
            if names:
                info["driver_ok"] = True
                info["gpus"] = len(names)
                info["names"] = names
                if total_mib > 0:
                    info["total_vram_gib"] = round(total_mib / 1024.0, 1)
                elif Path("/proc/meminfo").exists():
                    for mline in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                        if mline.startswith("MemTotal:"):
                            kb = float(mline.split()[1])
                            info["total_vram_gib"] = round(kb / (1024.0 * 1024.0), 1)
                            break
                c0 = caps[0].replace(".", "")
                info["arch"] = f"sm_{c0}" if c0.isdigit() else None
    except Exception:
        pass

    net_root = Path("/sys/class/net")
    if net_root.exists():
        best_mbps = 0
        for nic in net_root.iterdir():
            if nic.name == "lo":
                continue
            sp = nic / "speed"
            try:
                val = int(sp.read_text(encoding="utf-8").strip())
                if val > best_mbps:
                    best_mbps = val
            except Exception:
                continue
        if best_mbps > 0:
            info["link_gbps"] = round(best_mbps / 1000.0, 1)

    return info


def _detect_platform() -> str:
    return _platform.system()


def resolve_mac_server_binary(explicit_bin: str | None = None, model: dict[str, Any] | None = None) -> Path:
    if explicit_bin:
        return Path(explicit_bin).expanduser()
    caps = _model_caps(model) if isinstance(model, dict) else {}
    bin_name = str(caps.get("standalone_mac_binary") or "hybridafd-mac-server")
    repo_cand = REPO_ROOT / ".build" / "bin" / bin_name
    if repo_cand.exists():
        return repo_cand
    docker_cand = Path("/opt/hybridafd/bin") / bin_name
    if docker_cand.exists():
        return docker_cand
    return repo_cand


def _estimate_drafter_vram_gib(model: dict[str, Any], drafter_arg: str | None, eff_slots: int) -> float:
    if not drafter_arg:
        return 0.0
    top_d = model.get("drafter")
    if isinstance(top_d, dict) and top_d.get("gib") is not None:
        return float(top_d["gib"])
    opt = model.get("optional_drafters") or []
    if isinstance(opt, list) and opt:
        d0 = opt[0]
        if "base_vram_gib" in d0 and "per_slot_vram_gib" in d0:
            return round(float(d0["base_vram_gib"]) + float(d0["per_slot_vram_gib"]) * max(1, int(eff_slots)), 3)
        if "vram_gib" in d0:
            return float(d0["vram_gib"])
    return 0.0


def _collect_inherited_overrides() -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in os.environ.items():
        if not v:
            continue
        if k in ("AFD_SIM_VRAM_GIB", "TF_AFD_METAL_LIMIT_GIB", "AFD_NO_MTP") or k.startswith("AFD_DFLASH2_"):
            out[k] = v
    return out


def resolve_coordinator_binary(
    model: dict[str, Any],
    explicit_bin: str | None = None,
    *,
    rank1: bool = False,
) -> Path:
    if explicit_bin:
        return Path(explicit_bin).expanduser()
    caps = _model_caps(model)
    if rank1:
        bin_name = str(caps.get("multihost_tp2_rank1_binary") or "hybridafd-dsv41-rank1")
    else:
        bin_name = str(caps.get("coordinator_binary") or "hybridafd-server")
    repo_cand = REPO_ROOT / ".build" / "bin" / bin_name
    if repo_cand.exists():
        return repo_cand
    docker_cand = Path("/opt/hybridafd/bin") / bin_name
    if docker_cand.exists():
        return docker_cand
    return repo_cand


def parse_worker_addr(raw: str, default_port: int) -> tuple[str, int]:
    if ":" in raw:
        host, port_s = raw.rsplit(":", 1)
        try:
            port = int(port_s)
        except ValueError:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid port in --worker '{raw}'.") from None
        return host.strip(), port
    return raw.strip(), default_port


def _run_standalone_serve(
    args: Any,
    *,
    cat: Catalog,
    model: dict[str, Any],
    gpu_probe_fn: Any,
    mac_probe_fn: Any,
    platform_fn: Any,
    run_fn: Any,
) -> dict[str, Any]:
    slug = model["slug"]
    backbone_layers = model_backbone_layers(model)
    if not bool(model.get("standalone_supported", False)):
        raise HybridAFDError(
            "ERR_UNSUPPORTED_MODEL",
            f"Model '{slug}' does not support single-machine --standalone mode.",
            fix="Use split mode with `--worker <mac-ip:port>` or pick a standalone-capable model (e.g. qwen4-35b-fp8, qwen4-35b-bf16).",
        )

    # Reject split-only flags when --standalone is set
    conflicts: list[str] = []
    fp8_weights_raw = getattr(args, "fp8_weights", None)
    local_fp8_dir: Path | None = Path(fp8_weights_raw).expanduser() if fp8_weights_raw else None
    local_layer_mask_raw = getattr(args, "local_layer_mask", None)
    if local_fp8_dir is not None:
        if not (model.get("quant_family") == "bf16" and bool(model.get("supports_local_layer_mask"))):
            raise HybridAFDError(
                "ERR_UNSUPPORTED_MODEL",
                f"--fp8-weights single-GPU BF16+FP8 sandwich requires a BF16 catalog model with supports_local_layer_mask=true (got {slug}).",
            )
        rq_raw = getattr(args, "remote_quant", None)
        if rq_raw is not None and str(rq_raw).strip().lower() != "fp8":
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--fp8-weights only supports --remote-quant fp8 (got {rq_raw!r}).",
            )
        if local_layer_mask_raw is None and getattr(args, "local_layers", None) is None:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                "--fp8-weights requires `--local-layer-mask <ranges|hex>` (or `--local-layers <K>`) to select BF16 layers.",
            )
    elif local_layer_mask_raw is not None:
        conflicts.append("--local-layer-mask (requires --fp8-weights in --standalone mode)")

    # Reject split-only flags when --standalone is set
    if getattr(args, "worker", None):
        conflicts.append("--worker")
    if getattr(args, "worker_peer1", None):
        conflicts.append("--worker-peer1")
    if local_fp8_dir is None and getattr(args, "local_layers", None) is not None and int(args.local_layers) != backbone_layers:
        conflicts.append(f"--local-layers {args.local_layers} (standalone runs all {backbone_layers} layers locally)")
    if getattr(args, "rank1_local_layers", None) is not None:
        conflicts.append("--rank1-local-layers")
    if getattr(args, "gpus", None) is not None and int(args.gpus) > 1:
        conflicts.append(f"--gpus {args.gpus}")
    if getattr(args, "tp_rank", None) is not None:
        conflicts.append("--tp-rank")
    if getattr(args, "tp_master", None):
        conflicts.append("--tp-master")
    if getattr(args, "token", None):
        conflicts.append("--token")
    for flag, attr in (
        ("--nic0-iface", "nic0_iface"),
        ("--nic0-src-ip", "nic0_src_ip"),
        ("--nic1-iface", "nic1_iface"),
        ("--nic1-src-ip", "nic1_src_ip"),
        ("--engram-offload", "engram_offload"),
        ("--dspark-block", "dspark_block"),
        ("--dspark-policy", "dspark_policy"),
        ("--dspark-min-k", "dspark_min_k"),
    ):
        if getattr(args, attr, None) is not None:
            conflicts.append(flag)
    if local_fp8_dir is None and getattr(args, "remote_quant", None) is not None:
        conflicts.append("--remote-quant")
    if getattr(args, "skip_worker_probe", False):
        conflicts.append("--skip-worker-probe")
    if conflicts:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Split-only option(s) cannot be combined with --standalone: {', '.join(conflicts)}.",
        )

    dry_run = bool(getattr(args, "dry_run", False))
    strict = bool(getattr(args, "strict", False))
    unsafe_no_auth = bool(getattr(args, "unsafe_no_auth", False))
    host = str(getattr(args, "host", "127.0.0.1") or "127.0.0.1")
    port = int(getattr(args, "port", DEFAULT_API_PORT) or DEFAULT_API_PORT)
    if not (1 <= port <= 65535):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--port must be in 1..65535 (got {port}).")
    api_key = getattr(args, "api_key", None) or os.environ.get("HYBRIDAFD_API_KEY")
    if not _is_loopback(host) and not api_key and not unsafe_no_auth:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Refusing non-loopback HTTP bind on {host}:{port} without `--api-key` / `HYBRIDAFD_API_KEY` (pass `--unsafe-no-auth` to override).",
            details={"host": host, "port": port},
        )

    ple_offload_raw = getattr(args, "ple_offload", None)
    ple_offload_req: str | None = str(ple_offload_raw) if ple_offload_raw is not None else None
    if ple_offload_req is not None and ple_offload_req not in ("auto", "ram", "rtx_ram", "nvme"):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--ple-offload must be auto, ram, rtx_ram, or nvme (got {ple_offload_req!r}).")

    weights_raw = getattr(args, "weights", None)
    if not weights_raw:
        raise HybridAFDError("ERR_INVALID_ARGS", "Missing required `--weights <dir>` argument.")
    weights_dir = Path(weights_raw).expanduser()

    plat = str(platform_fn()).strip()
    is_mac = plat == "Darwin"
    execution_topology = "standalone_mac" if is_mac else "standalone_gpu"
    caps = _model_caps(model)

    vision_requested = bool(getattr(args, "vision", False))
    if vision_requested and not (bool(model.get("has_vision", False)) or bool(caps.get("has_vision", False))):
        raise HybridAFDError(
            "ERR_UNSUPPORTED_MODEL",
            f"--vision is not supported for '{slug}' (model does not declare has_vision=true).",
        )

    engram_dir_raw = getattr(args, "engram_dir", None) or os.environ.get("TF_DSV41_ENGRAM_DIR")
    engram_dir: Path | None = Path(engram_dir_raw).expanduser() if engram_dir_raw else None
    if engram_dir is None and (weights_dir / "engram-manifest.json").is_file():
        engram_dir = weights_dir

    binary = (
        resolve_mac_server_binary(getattr(args, "binary", None), model)
        if is_mac
        else resolve_coordinator_binary(model, getattr(args, "binary", None))
    )

    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Binary check (platform-aware remediation)
    if not binary.exists():
        mac_build_hint = (
            "bash scripts/build_dsv41_mac.sh"
            if binary.name == "hybridafd-dsv41-mac-server"
            else "bash scripts/build_mac.sh --target server"
        )
        fix_cmd = (
            f"Build with `{mac_build_hint}` or fetch prebuilt binaries with `python3 scripts/fetch_binaries.py --version v0.2.0`."
            if is_mac
            else "Build with `bash scripts/build_cuda.sh` or fetch prebuilt binaries with `python3 scripts/fetch_binaries.py --version v0.2.0`."
        )
        if not dry_run:
            raise HybridAFDError(
                "ERR_BINARY_MISSING",
                f"Standalone server binary not found: {binary}",
                fix=fix_cmd,
                details={"binary": str(binary), "execution_topology": execution_topology},
            )
        checks.append({"check": "binary", "status": "WARN", "detail": f"not built yet ({binary})"})
        warnings.append(f"Standalone server binary not found: {binary}")
    else:
        checks.append({"check": "binary", "status": "PASS", "detail": str(binary)})

    # 2. Complete standalone weights validation (rejects sliced indexes & missing shards)
    engram_gib = float(model.get("engram_gib") or 0.0)
    if weights_dir.exists():
        wval = validate_local_weights(weights_dir, model, "standalone", engram_dir=engram_dir)
        checks.append({"check": "weights", "status": "PASS", "detail": f"{wval['shard_count']} shards ({wval['total_gib']:.1f} GiB, standalone full)"})
    else:
        if not dry_run:
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"Weights directory not found: {weights_dir}",
                fix=f"Run `./hybridafd download --model {slug} --role standalone --dir {weights_dir}`",
            )
        checks.append({"check": "weights", "status": "WARN", "detail": f"missing in dry-run ({weights_dir})"})
        warnings.append(f"Weights directory not found: {weights_dir}")

    if engram_gib > 0.0 and is_mac:
        ed = engram_dir or weights_dir
        has_manifest = (ed / "engram-manifest.json").is_file()
        has_tokmap = (ed / "engram-token-map.bin").is_file() or (weights_dir / "engram-token-map.bin").is_file()
        if has_manifest and has_tokmap:
            checks.append({"check": "engram", "status": "PASS", "detail": f"packed Engram ready ({ed})"})
        elif not dry_run:
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"Standalone Mac {slug} requires packed Engram files (`engram-manifest.json` and `engram-token-map.bin`) in {ed}.",
                fix=(
                    f"Run `.build/bin/tf-dsv41-engram-pack pack {weights_dir} {ed}` and "
                    f"`.build/bin/tf-dsv41-token-map --tokenizer {weights_dir / 'tokenizer.json'} --config {weights_dir / 'config.json'} --output {ed / 'engram-token-map.bin'}`."
                ),
            )
        else:
            msg = f"Packed Engram files not found yet in {ed} (dry-run)."
            warnings.append(msg)
            checks.append({"check": "engram", "status": "WARN", "detail": msg})

    # 3. Optional drafter directory preflight & --no-drafts validation
    no_drafts = bool(getattr(args, "no_drafts", False))
    drafter_dir = getattr(args, "drafter", None)
    if no_drafts and drafter_dir:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "`--no-drafts` cannot be combined with `--drafter`.",
            fix="Omit `--drafter` when launching with `--no-drafts`.",
        )
    eff_ctx = int(getattr(args, "context", None) or model.get("default_context", 32768))
    eff_slots = int(getattr(args, "parallel", None) or model.get("default_slots", 4))
    drafter_gib = _estimate_drafter_vram_gib(model, drafter_dir, eff_slots)
    if drafter_dir:
        dp = Path(drafter_dir).expanduser()
        opt_dr = (model.get("optional_drafters") or [None])[0] if isinstance(model.get("optional_drafters"), list) else None
        if dp.exists() or not dry_run:
            dval = validate_drafter_weights(dp, model, drafter_entry=opt_dr, verify_sha256=False)
            checks.append({"check": "drafter", "status": "PASS", "detail": f"{dp} ({dval['total_gib']:.2f} GiB)"})
        else:
            checks.append({"check": "drafter", "status": "WARN", "detail": f"missing in dry-run ({dp})"})
            warnings.append(f"Drafter directory not found: {dp}")

    ple_gib = float(model.get("ple_gib") or 0.0)
    vision_gib = float(model.get("vision_vram_gib") or 0.0) if vision_requested else 0.0
    active_weights_gib = round(max(0.0, float(model["total_gib"]) - ple_gib - engram_gib) + vision_gib, 1)

    resolved_ple: str
    if is_mac:
        mac = mac_probe_fn()
        wired_mb = mac.get("wired_limit_mb")
        # Fail closed in standalone mode when wired_limit_mb is None or != 0!
        if wired_mb is None or int(wired_mb) != 0:
            raise HybridAFDError(
                "ERR_WIRED_LIMIT",
                f"macOS iogpu.wired_limit_mb is {wired_mb!r} (must be 0 for 0.00 MB swap standalone Metal 4 serving).",
                fix="Run `sudo sysctl iogpu.wired_limit_mb=0` on this Mac and retry.",
                details={"mac": mac},
            )
        checks.append({"check": "wired_limit", "status": "PASS", "detail": "iogpu.wired_limit_mb = 0"})
        mac_ram = float(mac.get("ram_gib") or 0.0)
        wired_cap = mac_wired_cap_gib(mac_ram) if mac_ram > 0 else 0.0
        min_mac = float(model.get("standalone_mac_min_gib") or active_weights_gib)
        if wired_cap <= 0:
            if not dry_run:
                raise HybridAFDError(
                    "ERR_MAC_MEMORY_CAP",
                    "Unable to determine macOS unified memory size for standalone preflight.",
                    details={"mac": mac},
                )
            warnings.append("Unable to determine macOS unified memory size (dry-run).")
            checks.append({"check": "mac_memory", "status": "WARN", "detail": "unknown Mac RAM (dry-run)"})
            resolved_ple = "rtx_ram" if ple_offload_req in ("ram", "rtx_ram") else (ple_offload_req or "nvme")
        else:
            if wired_cap < min_mac:
                raise HybridAFDError(
                    "ERR_MAC_MEMORY_CAP",
                    f"Detected Mac wired cap ({wired_cap:.1f} GiB on {mac_ram:.0f} GiB Mac) is below {slug} standalone floor ({min_mac:.1f} GiB).",
                    details={"mac_ram_gib": mac_ram, "mac_wired_cap_gib": wired_cap, "standalone_mac_min_gib": min_mac},
                )
            mem = compute_standalone_memory_budget(
                model,
                standalone_kind="mac",
                total_mem_gib=mac_ram,
                is_unified_cuda=False,
                requested_ple=ple_offload_req,
                eff_ctx=eff_ctx,
                eff_slots=eff_slots,
                drafter_gib=drafter_gib,
            )
            resolved_ple = mem["resolved_ple"]
            est_mac_gib = mem["used_gib"]
            if not mem["fits"]:
                raise HybridAFDError(
                    "ERR_MAC_MEMORY_CAP",
                    f"Estimated standalone Mac memory ({est_mac_gib:.1f} GiB with ple={resolved_ple}, {eff_slots}x {eff_ctx // 1024}K KV) exceeds wired cap ({wired_cap:.1f} GiB on {mac_ram:.0f} GiB Mac).",
                    fix="Use `--ple-offload nvme`, reduce `--context`/`--parallel`, or pair with a GPU in split mode.",
                    details={"est_mac_gib": est_mac_gib, "mac_wired_cap_gib": wired_cap, "ple_offload": resolved_ple},
                )
            if drafter_dir and (wired_cap - est_mac_gib) < 1.5:
                msg = f"Tight Mac wired headroom with --drafter ({est_mac_gib:.1f} / {wired_cap:.1f} GiB); engine will fail closed if drafter admission exceeds cap."
                warnings.append(msg)
                checks.append({"check": "drafter_headroom", "status": "WARN", "detail": msg})
            checks.append({"check": "mac_memory", "status": "PASS", "detail": f"{est_mac_gib:.1f} / {wired_cap:.1f} GiB wired cap (ple={resolved_ple})"})
    else:
        gpu = gpu_probe_fn()
        if not gpu.get("driver_ok"):
            if not dry_run:
                raise HybridAFDError("ERR_CUDA_ARCH", "NVIDIA CUDA driver not detected via `nvidia-smi`.", details={"gpu": gpu})
            checks.append({"check": "cuda_driver", "status": "WARN", "detail": "nvidia-smi unavailable (dry-run)"})
            warnings.append("CUDA driver not detected on this host.")
            resolved_ple = "rtx_ram" if ple_offload_req in ("ram", "rtx_ram") else (ple_offload_req or "auto")
        else:
            arch = gpu.get("arch")
            if arch not in CUDA_TUNING_ARCHES:
                raise HybridAFDError(
                    "ERR_CUDA_ARCH",
                    f"Unsupported GPU compute capability '{arch}' (HybridAFD requires Blackwell sm_120 or sm_121).",
                    details={"gpu": gpu},
                )
            checks.append({"check": "cuda_arch", "status": "PASS", "detail": f"{gpu['gpus']}x {', '.join(gpu['names'])} ({arch})"})
            vram = float(gpu.get("total_vram_gib") or 0.0)
            min_gpu = float(model.get("standalone_gpu_min_gib") or (active_weights_gib + 4.0))
            if vram <= 0:
                if not dry_run:
                    raise HybridAFDError("ERR_VRAM_CAP", "Unable to determine GPU VRAM size for standalone preflight.", details={"gpu": gpu})
                warnings.append("Unable to determine GPU VRAM size (dry-run).")
                checks.append({"check": "vram", "status": "WARN", "detail": "unknown GPU VRAM (dry-run)"})
                resolved_ple = "rtx_ram" if ple_offload_req in ("ram", "rtx_ram") else (ple_offload_req or "auto")
            else:
                if vram < min_gpu:
                    raise HybridAFDError(
                        "ERR_VRAM_CAP",
                        f"Detected GPU VRAM ({vram:.1f} GiB) is below {slug} standalone floor ({min_gpu:.1f} GiB); use split HybridAFD with an Apple Silicon Mac.",
                        details={"vram_gib": vram, "standalone_gpu_min_gib": min_gpu},
                    )
                cuda_target_meta = (cat.data.get("cuda_targets") or {}).get(str(arch)) or {}
                is_unified_cuda = cuda_target_meta.get("memory_type") == "unified_cuda"
                mem = compute_standalone_memory_budget(
                    model,
                    standalone_kind="gpu",
                    total_mem_gib=vram,
                    is_unified_cuda=is_unified_cuda,
                    requested_ple=ple_offload_req,
                    eff_ctx=eff_ctx,
                    eff_slots=eff_slots,
                    drafter_gib=drafter_gib,
                )
                resolved_ple = mem["resolved_ple"]
                est_gpu_gib = mem["used_gib"]
                usable_vram = mem["budget_gib"]
                if not mem["fits"]:
                    raise HybridAFDError(
                        "ERR_VRAM_CAP",
                        f"Estimated standalone GPU memory ({est_gpu_gib:.1f} GiB with ple={resolved_ple}, {eff_slots}x {eff_ctx // 1024}K KV) exceeds usable VRAM budget ({usable_vram:.1f} / {vram:.1f} GiB).",
                        fix="Use `--ple-offload nvme`, reduce `--context`/`--parallel`, or pair with an Apple Silicon Mac in split mode.",
                        details={
                            "est_gpu_gib": est_gpu_gib,
                            "usable_vram_gib": usable_vram,
                            "vram_gib": vram,
                            "host_rss_overhead_gib": mem["host_rss_overhead_gib"],
                            "ple_offload": resolved_ple,
                        },
                    )
                if drafter_dir and (usable_vram - est_gpu_gib) < 1.5:
                    msg = f"Tight GPU VRAM headroom with --drafter ({est_gpu_gib:.1f} / {usable_vram:.1f} GiB usable); engine will fail closed if drafter admission exceeds cap."
                    warnings.append(msg)
                    checks.append({"check": "drafter_headroom", "status": "WARN", "detail": msg})
                checks.append({"check": "vram", "status": "PASS", "detail": f"{est_gpu_gib:.1f} / {usable_vram:.1f} GiB usable (ple={resolved_ple})"})

    if strict and warnings:
        raise HybridAFDError(
            "ERR_STRICT_WARNING",
            f"--strict escalated {len(warnings)} warning(s) to failure: {warnings[0]}",
            details={"warnings": warnings, "checks": checks},
        )

    argv = [
        str(binary),
        "serve",
        str(weights_dir),
        "--host", host,
        "--port", str(port),
        "--no-update-check",
    ]
    if getattr(args, "no_thinking", False):
        argv.append("--no-thinking")
    if vision_requested:
        argv.append("--vision")
    auto_drafter_file = caps.get("auto_drafter_file")
    if no_drafts:
        argv.append("--no-drafts")
    elif drafter_dir:
        argv.extend(["--drafter", str(Path(drafter_dir).expanduser())])
    elif isinstance(auto_drafter_file, str) and auto_drafter_file and (weights_dir / auto_drafter_file).is_file():
        argv.extend(["--drafter", str(weights_dir)])
    context_val = getattr(args, "context", None)
    if context_val is not None:
        argv.extend(["--context", str(int(context_val))])
    parallel_val = getattr(args, "parallel", None)
    if parallel_val is not None:
        argv.extend(["--parallel", str(int(parallel_val))])

    env_vars: dict[str, str] = {
        "AFD_PLE_OFFLOAD": resolved_ple,
    }
    if engram_dir is not None:
        env_vars["TF_DSV41_ENGRAM_DIR"] = str(engram_dir)
        env_vars["TF_DSV41_ASSETS"] = str(engram_dir)
    if is_mac and binary.name == "hybridafd-dsv41-mac-server":
        # Calibrated Apple Silicon defaults (overridable via caller environment):
        # - measure real chip verify/draft curve in ~1.4s at boot
        # - keep DSpark active through C=4 (<=16 rows single launch) and plain at C>=5 for peak C=8
        # - use 32M-row (~17 GiB) Engram cache + 32 NVMe readers on 512 GiB Macs (+74% cold prose)
        env_vars["TF_DSV41_CALIB"] = os.environ.get("TF_DSV41_CALIB", "measure")
        env_vars["TF_DSV41_DRAFT_PLAIN_STREAMS"] = os.environ.get("TF_DSV41_DRAFT_PLAIN_STREAMS", "5")
        env_vars["TF_DSV41_ENGRAM_READERS"] = os.environ.get("TF_DSV41_ENGRAM_READERS", "32")
        if os.environ.get("TF_DSV41_ENGRAM_CACHE"):
            env_vars["TF_DSV41_ENGRAM_CACHE"] = os.environ["TF_DSV41_ENGRAM_CACHE"]
        elif mac_ram >= 384.0:
            env_vars["TF_DSV41_ENGRAM_CACHE"] = "33554432"
    elif os.environ.get("TF_DSV41_ENGRAM_CACHE"):
        env_vars["TF_DSV41_ENGRAM_CACHE"] = os.environ["TF_DSV41_ENGRAM_CACHE"]
    local_fp8_mask_hex: str | None = None
    if local_fp8_dir is not None:
        if is_mac:
            raise HybridAFDError(
                "ERR_UNSUPPORTED_MODEL",
                "--fp8-weights single-GPU BF16+FP8 sandwich is only supported on Linux CUDA hosts.",
            )
        if not (local_fp8_dir / "config.json").is_file() and not dry_run:
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"--fp8-weights directory is missing config.json: {local_fp8_dir}",
            )
        if local_layer_mask_raw is not None:
            from .catalog import parse_layer_mask_spec
            try:
                mask_indices = sorted(parse_layer_mask_spec(str(local_layer_mask_raw), backbone_layers))
            except ValueError as exc:
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --local-layer-mask: {exc}") from exc
        else:
            k_val = int(args.local_layers)
            if not (1 <= k_val < backbone_layers):
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"--local-layers with --fp8-weights must be in 1..{backbone_layers - 1} (got {k_val}).",
                )
            mask_indices = list(range(k_val))
        if not (1 <= len(mask_indices) < backbone_layers):
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--fp8-weights requires 1..{backbone_layers - 1} BF16 layers (got {len(mask_indices)}).",
            )
        local_fp8_mask_hex = hex(sum(1 << i for i in mask_indices))
        env_vars["AFD_LOCAL_FP8_WEIGHTS_DIR"] = str(local_fp8_dir)
        env_vars["AFD_LOCAL_LAYER_MASK"] = local_fp8_mask_hex
        env_vars["AFD_REMOTE_QUANT"] = "fp8"
    elif not is_mac:
        env_vars["AFD_LOCAL_LAYERS"] = str(backbone_layers)
    if no_drafts:
        env_vars["AFD_NO_MTP"] = "1"
        env_vars["TF_AFD_NO_MTP"] = "1"
    if api_key:
        env_vars["HYBRIDAFD_API_KEY"] = api_key
    if unsafe_no_auth:
        env_vars["HYBRIDAFD_ALLOW_UNAUTHENTICATED_LAN"] = "1"
        env_vars["HYBRIDAFD_UNSAFE_NO_AUTH"] = "1"

    env_unset = [
        "AFD_WORKER",
        "TF_AFD_LOCAL_LAYER_MASK",
        "TF_AFD_LOCAL_MASK",
        "TF_AFD_REMOTE",
        "TF_AFD_LOCAL_LAYERS",
        "HYBRIDAFD_TOKEN",
        "AFD_TOKEN",
    ]
    if local_fp8_dir is None:
        env_unset.extend(["AFD_LOCAL_FP8_WEIGHTS_DIR", "AFD_REMOTE_QUANT", "AFD_LOCAL_LAYER_MASK"])
    else:
        env_unset.append("AFD_LOCAL_LAYERS")
    if not drafter_dir:
        env_unset.append("AFD_DRAFTER")

    def _redact_env(d: dict[str, str]) -> dict[str, str]:
        return {k: ("<redacted>" if ("TOKEN" in k or "API_KEY" in k) else v) for k, v in d.items()}

    payload: dict[str, Any] = {
        "ok": True,
        "mode": "dry_run" if dry_run else "running",
        "execution_topology": execution_topology,
        "model": slug,
        "gpus": 0 if is_mac else 1,
        "multi_rank": False,
        "local_layers": backbone_layers,
        "rank1_local_layers": None,
        "local_moe_layers": backbone_layers,
        "remote_moe_layers": 0,
        "listen": f"http://{host}:{port}",
        "stats_port": None,
        "worker": None,
        "worker_peer1": None,
        "ple_offload": resolved_ple,
        "drafter": str(Path(drafter_dir).expanduser()) if drafter_dir else None,
        "auth": "api_key (env: HYBRIDAFD_API_KEY)" if api_key else ("loopback" if _is_loopback(host) else "none (unsafe)"),
        "checks": checks,
        "warnings": warnings,
        "env": _redact_env(env_vars),
        "env_unset": env_unset,
        "inherited_overrides": _collect_inherited_overrides(),
        "command": argv,
    }
    if dry_run:
        return payload

    if not getattr(args, "json", False):
        print(format_serve_human(payload), flush=True)
        payload["_banner_printed"] = True

    run_env = os.environ.copy()
    for k in env_unset:
        run_env.pop(k, None)
    run_env.update(env_vars)
    if not is_mac:
        lib_dir = str(REPO_ROOT / ".build" / "lib")
        if Path(lib_dir).is_dir():
            cur_ld = run_env.get("LD_LIBRARY_PATH", "")
            run_env["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur_ld}" if cur_ld else lib_dir

    if run_fn is subprocess.run and not getattr(args, "json", False):
        os.execvpe(argv[0], argv, run_env)
    proc = run_fn(argv, env=run_env, check=False)
    payload["returncode"] = getattr(proc, "returncode", 0)
    return payload


def _load_serve_lock_defaults(lock_path_raw: str) -> dict[str, Any]:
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
        "link_topology": ac.get("link_topology"),
        "offload_mode": ac.get("offload_mode"),
        "context": ac.get("max_context"),
        "parallel": ac.get("slots"),
        "worker": ac.get("worker_addr"),
    }


def run_serve_cmd(
    args: Any,
    *,
    catalog: Catalog | None = None,
    gpu_probe_fn: Any = probe_gpu_local,
    mac_probe_fn: Any = probe_mac_local,
    platform_fn: Any = _detect_platform,
    worker_probe_fn: Any = probe_worker_tcp,
    run_fn: Any = subprocess.run,
) -> dict[str, Any]:
    """Execute `./hybridafd serve` (split GPU coordinator or single-machine `--standalone`)."""
    standalone = bool(getattr(args, "standalone", False))
    lock_raw = getattr(args, "lock", None)
    if standalone and lock_raw:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "Split-only option(s) cannot be combined with --standalone: --lock.",
        )
    lock_defaults: dict[str, Any] = _load_serve_lock_defaults(lock_raw) if lock_raw else {}

    model_arg = getattr(args, "model", None) or lock_defaults.get("model")
    if not model_arg:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "Missing required `--model <slug>` argument (or pass `--lock <hybridafd.lock.json>`).",
        )
    cat = catalog or Catalog.load()
    model = cat.get_model(model_arg)
    if standalone:
        return _run_standalone_serve(
            args,
            cat=cat,
            model=model,
            gpu_probe_fn=gpu_probe_fn,
            mac_probe_fn=mac_probe_fn,
            platform_fn=platform_fn,
            run_fn=run_fn,
        )
    slug = model["slug"]
    caps = _model_caps(model)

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
    default_gpus = int(caps.get("default_gpus", 1))
    if gpus_raw is not None:
        requested_gpus = int(gpus_raw)
    elif rank1_local_layers is not None and rank1_local_layers > local_layers:
        requested_gpus = 2
    else:
        requested_gpus = default_gpus

    tp_rank_raw = getattr(args, "tp_rank", None)
    tp_rank: int | None = int(tp_rank_raw) if tp_rank_raw is not None else None
    tp_master = getattr(args, "tp_master", None)
    tp_port = int(getattr(args, "tp_port", DEFAULT_TP_PORT) or DEFAULT_TP_PORT)
    is_multihost_tp2 = tp_rank is not None
    if is_multihost_tp2:
        if not bool(caps.get("supports_multihost_tp2", False)):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--tp-rank is not supported for {slug}.")
        if tp_rank not in (0, 1):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--tp-rank must be 0 or 1 (got {tp_rank}).")
        if not tp_master:
            raise HybridAFDError("ERR_INVALID_ARGS", "--tp-rank requires --tp-master <rank0-ipv4>.")
        requested_gpus = 2

    max_gpus = int(caps.get("max_gpus", 2))
    if requested_gpus not in (1, 2):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--gpus must be 1 or 2 (got {requested_gpus}).")
    if requested_gpus > max_gpus:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"{slug} runs on {max_gpus} CUDA GPU (--gpus {max_gpus}); tensor-parallel ranks are not supported for this model.",
            fix=f"Re-run with --gpus {max_gpus}.",
        )

    if rank1_local_layers is not None and not bool(caps.get("supports_rank1_local_layers", False)):
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--rank1-local-layers is not supported for {slug}.",
        )
    if rank1_local_layers is not None and requested_gpus < 2:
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
    stats = eff

    dry_run = bool(getattr(args, "dry_run", False))
    strict = bool(getattr(args, "strict", False))
    skip_probe = bool(getattr(args, "skip_worker_probe", False))
    unsafe_no_auth = bool(getattr(args, "unsafe_no_auth", False))

    host = str(getattr(args, "host", "127.0.0.1") or "127.0.0.1")
    port = int(getattr(args, "port", DEFAULT_API_PORT) or DEFAULT_API_PORT)
    if not (1 <= port <= 65535):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--port must be in 1..65535 (got {port}).")
    stats_port: int | None = None
    if bool(caps.get("stats_sidecar", False)):
        explicit_stats_env = os.environ.get("AFD_STATS_PORT", "").strip()
        if explicit_stats_env:
            try:
                stats_port = int(explicit_stats_env)
            except ValueError as exc:
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"AFD_STATS_PORT must be an integer in 1..65535 (got {explicit_stats_env!r}).",
                ) from exc
            if not (1 <= stats_port <= 65535):
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"AFD_STATS_PORT must be in 1..65535 (got {stats_port}).",
                )
            if stats_port == port:
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"AFD_STATS_PORT ({stats_port}) must not equal HTTP API --port ({port}).",
                )
        else:
            if port >= 65535:
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"--port {port} leaves no adjacent stats sidecar port (set AFD_STATS_PORT explicitly).",
                )
            stats_port = default_stats_port(port)
    api_key = getattr(args, "api_key", None) or os.environ.get("HYBRIDAFD_API_KEY")

    # Security hard-fail: refuse non-loopback bind without API key unless --unsafe-no-auth
    if not _is_loopback(host) and not api_key and not unsafe_no_auth:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Refusing non-loopback HTTP bind on {host}:{port} without `--api-key` / `HYBRIDAFD_API_KEY` (pass `--unsafe-no-auth` to override).",
            details={"host": host, "port": port},
        )

    worker_raw = getattr(args, "worker", None) or lock_defaults.get("worker")
    if not worker_raw:
        if is_multihost_tp2 and tp_rank == 1:
            worker_raw = f"127.0.0.1:{DEFAULT_WORKER_PORT}"
            skip_probe = True
        else:
            raise HybridAFDError("ERR_INVALID_ARGS", "Missing required `--worker <mac-ip:port>` argument.")
    default_wport = int(caps.get("default_worker_port", DEFAULT_WORKER_PORT))
    worker_host, worker_port = parse_worker_addr(worker_raw, default_wport)
    worker_token = getattr(args, "token", None) or os.environ.get("HYBRIDAFD_TOKEN")
    if is_multihost_tp2 and not _is_loopback(str(tp_master)) and not worker_token:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Multi-host TP=2 control channel on {tp_master}:{tp_port} requires `--token` / `HYBRIDAFD_TOKEN`.",
            fix="Export HYBRIDAFD_TOKEN='<shared-secret>' on both DGX Spark hosts and the Mac worker.",
        )

    link_topo_arg = getattr(args, "link_topology", None)
    if link_topo_arg is None and lock_defaults.get("link_topology") in VALID_LINK_TOPOLOGIES:
        link_topology = str(lock_defaults["link_topology"])
    else:
        link_topology = str(link_topo_arg or "single_10gbe")
    if link_topology not in VALID_LINK_TOPOLOGIES:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--link-topology must be one of {', '.join(VALID_LINK_TOPOLOGIES)} (got {link_topology!r}).",
        )
    engine_topology = _engine_link_topology(link_topology)
    is_dual_striped = (engine_topology == "dual_10gbe_striped")
    worker_peer1_raw = getattr(args, "worker_peer1", None)
    peer1_host: str | None = None
    peer1_port: int | None = None
    nic0_iface = getattr(args, "nic0_iface", None)
    nic0_src_ip = getattr(args, "nic0_src_ip", None)
    nic1_iface = getattr(args, "nic1_iface", None)
    nic1_src_ip = getattr(args, "nic1_src_ip", None)
    if is_dual_striped:
        if not bool(caps.get("supports_dual_striped", False)):
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--link-topology {link_topology} is not supported for {slug}.",
            )
        if not worker_peer1_raw:
            raise HybridAFDError("ERR_INVALID_ARGS", f"--link-topology {link_topology} requires `--worker-peer1 <rank1-ip[:port]>`.")
        peer1_host, peer1_port = parse_worker_addr(worker_peer1_raw, worker_port)
    elif worker_peer1_raw:
        peer1_host, peer1_port = parse_worker_addr(worker_peer1_raw, worker_port)

    dspark_block_raw = getattr(args, "dspark_block", None)
    dspark_block: int | None = int(dspark_block_raw) if dspark_block_raw is not None else None
    if dspark_block is not None and not (1 <= dspark_block <= 8):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--dspark-block must be in 1..8 (got {dspark_block}).")
    dspark_policy_raw = getattr(args, "dspark_policy", None)
    dspark_policy: str | None = str(dspark_policy_raw) if dspark_policy_raw is not None else None
    if dspark_policy is not None and dspark_policy not in ("adaptive", "fixed"):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--dspark-policy must be adaptive or fixed (got {dspark_policy!r}).")
    dspark_min_k_raw = getattr(args, "dspark_min_k", None)
    dspark_min_k: int | None = int(dspark_min_k_raw) if dspark_min_k_raw is not None else None
    cap_dspark_block = caps.get("default_dspark_block")
    default_dspark_block = int(cap_dspark_block) if cap_dspark_block is not None else 7
    cap_dspark_policy = caps.get("default_dspark_policy")
    eff_block = dspark_block if dspark_block is not None else default_dspark_block
    if dspark_min_k is not None and not (1 <= dspark_min_k <= eff_block):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--dspark-min-k must be in 1..{eff_block} (got {dspark_min_k}).")
    supports_engram_offload = bool(caps.get("engram_offload", False))
    engram_offload_raw = getattr(args, "engram_offload", None)
    if (
        engram_offload_raw is None
        and bool(caps.get("engram_offload_from_lock", False))
        and lock_defaults.get("offload_mode") in ("auto", "rtx_ram", "nvme", "l14_nvme")
    ):
        engram_offload_raw = lock_defaults["offload_mode"]
    if supports_engram_offload or float(model.get("engram_gib") or 0) > 0:
        inherited_offload = os.environ.get("AFD_ENGRAM_OFFLOAD")
        if inherited_offload == "rtx_ram" and engram_offload_raw not in (None, "rtx_ram"):
            raise HybridAFDError(
                "ERR_INVALID_ARGS", "Engram selection conflicts with AFD_ENGRAM_OFFLOAD=rtx_ram.",
                fix="Use --engram-offload rtx_ram or unset AFD_ENGRAM_OFFLOAD and verify the disk path.",
            )
        if engram_offload_raw is None and inherited_offload:
            engram_offload_raw = inherited_offload
    engram_offload: str | None = str(engram_offload_raw) if engram_offload_raw is not None else None
    if engram_offload is not None and engram_offload not in ("auto", "rtx_ram", "nvme", "l14_nvme"):
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--engram-offload must be auto, rtx_ram, nvme, or l14_nvme (got {engram_offload!r}).",
        )
    supports_ple_offload = bool(caps.get("ple_offload", float(model.get("ple_gib") or 0) > 0))
    ple_offload_raw = getattr(args, "ple_offload", None)
    if ple_offload_raw is None and supports_ple_offload and lock_defaults.get("offload_mode") in ("auto", "rtx_ram", "nvme"):
        ple_offload_raw = lock_defaults["offload_mode"]
    ple_offload: str | None = str(ple_offload_raw) if ple_offload_raw is not None else None
    if ple_offload is not None and ple_offload not in ("auto", "ram", "rtx_ram", "nvme"):
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--ple-offload must be auto, ram, rtx_ram, or nvme (got {ple_offload!r}).",
        )
    if ple_offload == "ram":
        ple_offload = "rtx_ram"

    remote_quant_raw = getattr(args, "remote_quant", None)
    remote_quant: str | None = str(remote_quant_raw).strip().lower() if remote_quant_raw is not None else None
    if remote_quant == "":
        remote_quant = None
    if remote_quant is not None:
        if remote_quant == "fp8b128":
            remote_quant = "fp8"
        elif remote_quant in ("fp8-per-tensor", "fp8_per_tensor"):
            remote_quant = "fp8_pt"
        if remote_quant not in ("mxfp4", "nvfp4", "fp8", "bf16", "fp8_pt"):
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--remote-quant must be mxfp4, nvfp4, fp8, bf16, or fp8_pt (got {remote_quant_raw!r}).",
            )
    _local_q_raw = str(model.get("fp4_mode") or "").strip().lower()
    local_quant_slug: str | None = (
        "fp8" if _local_q_raw in ("fp8", "fp8b128")
        else ("fp8_pt" if _local_q_raw in ("fp8_pt", "fp8-per-tensor", "fp8_per_tensor")
              else (_local_q_raw if _local_q_raw in ("bf16", "mxfp4", "nvfp4") else None))
    )
    dual_quant_active = bool(remote_quant is not None and local_quant_slug is not None and remote_quant != local_quant_slug)
    if remote_quant is not None and local_quant_slug is None:
        raise HybridAFDError("ERR_INVALID_ARGS", "This model does not define a remote expert format.")
    if dual_quant_active:
        if not expert_contract.supports_pair(slug, local_quant_slug, remote_quant):
            raise HybridAFDError("ERR_INVALID_ARGS", "Unsupported experimental expert formats for this model.")
        if skip_probe or not stats["remote_moe_layers"] or peer1_host:
            raise HybridAFDError("ERR_INVALID_ARGS", "Experimental mixed precision requires one live worker and remote experts.")
        if not worker_token:
            raise HybridAFDError("ERR_AUTH_REQUIRED", "Experimental mixed precision requires an authenticated worker.")

    weights_raw = getattr(args, "weights", None)
    if not weights_raw:
        raise HybridAFDError("ERR_INVALID_ARGS", "Missing required `--weights <dir>` argument.")
    weights_dir = Path(weights_raw).expanduser()
    binary = resolve_coordinator_binary(
        model,
        getattr(args, "binary", None),
        rank1=(is_multihost_tp2 and tp_rank == 1),
    )

    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Binary check
    if not binary.exists():
        if not dry_run:
            raise HybridAFDError(
                "ERR_BINARY_MISSING",
                f"CUDA coordinator binary not found: {binary}",
                fix="Build with `bash scripts/build_cuda.sh` or use the multi-arch Docker image (`docker/Dockerfile`).",
                details={"binary": str(binary)},
            )
        checks.append({"check": "binary", "status": "WARN", "detail": f"not built yet ({binary})"})
        warnings.append(f"Coordinator binary not found: {binary}")
    else:
        checks.append({"check": "binary", "status": "PASS", "detail": str(binary)})

    vision_requested_split = bool(getattr(args, "vision", False))
    if vision_requested_split and not (bool(model.get("has_vision", False)) or bool(caps.get("has_vision", False))):
        raise HybridAFDError(
            "ERR_UNSUPPORTED_MODEL",
            f"--vision is not supported for '{slug}' (model does not declare has_vision=true).",
        )

    # 2. Weights check (including prepared GPU layout & Engram tables when declared)
    if weights_dir.exists():
        wval = validate_local_weights(weights_dir, model, "gpu")
        layout_validator_name = caps.get("prepared_gpu_layout")
        if isinstance(layout_validator_name, str) and layout_validator_name:
            layout_validator = PREPARED_GPU_LAYOUT_VALIDATORS.get(layout_validator_name)
            if layout_validator is None:
                raise HybridAFDError(
                    "ERR_CONFIG_NOT_FOUND",
                    f"Unknown prepared_gpu_layout capability {layout_validator_name!r} for model '{slug}'.",
                )
            layout_validator(weights_dir, local_layers)
        if vision_requested_split and layout_validator_name == "dsv41" and not (weights_dir / "model-vision.safetensors").is_file():
            if not dry_run:
                raise HybridAFDError(
                    "ERR_WEIGHTS_MISMATCH",
                    f"--vision requires model-vision.safetensors in prepared GPU directory {weights_dir}.",
                    fix=f"Re-run `python3 slicer/prepare_dsv41_gpu.py --src <raw-1214-dir> --dst {weights_dir} --local-layers {local_layers}` (without --no-vision).",
                )
            warnings.append(f"model-vision.safetensors not found in {weights_dir} (dry-run).")
            checks.append({"check": "vision_weights", "status": "WARN", "detail": "missing model-vision.safetensors (dry-run)"})
        checks.append({"check": "weights", "status": "PASS", "detail": f"{wval['shard_count']} shards ({wval['total_gib']:.1f} GiB)"})
    else:
        if not dry_run:
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"Weights directory not found: {weights_dir}",
                fix=f"Run `./hybridafd download --model {slug} --role gpu --local-layers {stats['remote_start_layer']} --dir {weights_dir}`",
            )
        checks.append({"check": "weights", "status": "WARN", "detail": f"missing in dry-run ({weights_dir})"})
        warnings.append(f"Weights directory not found: {weights_dir}")

    # 3. Local GPU driver, arch & VRAM check (exact MoE layer count!)
    gpu = gpu_probe_fn()
    drafter_arg = getattr(args, "drafter", None)
    eff_slots_split = int(getattr(args, "parallel", None) or model.get("default_slots", 4))
    if drafter_arg and bool(model.get("optional_drafters")):
        dp = Path(drafter_arg).expanduser()
        opt_dr = model["optional_drafters"][0]
        if dp.exists() or not dry_run:
            dval = validate_drafter_weights(dp, model, drafter_entry=opt_dr, verify_sha256=False)
            checks.append({"check": "drafter", "status": "PASS", "detail": f"{dp} ({dval['total_gib']:.2f} GiB)"})
        else:
            checks.append({"check": "drafter", "status": "WARN", "detail": f"missing in dry-run ({dp})"})
            warnings.append(f"Drafter directory not found: {dp}")
    drafter_gib = _estimate_drafter_vram_gib(model, drafter_arg, eff_slots_split)
    if drafter_gib == 0.0 and not bool(getattr(args, "no_drafts", False)):
        top_d = model.get("drafter")
        if isinstance(top_d, dict) and bool(top_d.get("bundled", False)) and top_d.get("gib") is not None:
            drafter_gib = float(top_d["gib"])
    local_moe_gib = float(stats.get("local_moe_gib", stats["local_moe_layers"] * float(model["per_layer_gib"])))
    vision_vram_gib = float(model.get("vision_vram_gib") or 0.0) if vision_requested_split else 0.0
    est_gpu_gib = round(float(model["base_coord_gib"]) + drafter_gib + local_moe_gib + vision_vram_gib, 1)
    if not gpu.get("driver_ok"):
        if not dry_run:
            raise HybridAFDError(
                "ERR_CUDA_ARCH",
                "NVIDIA CUDA driver not detected via `nvidia-smi`.",
                details={"gpu": gpu},
            )
        checks.append({"check": "cuda_driver", "status": "WARN", "detail": "nvidia-smi unavailable (dry-run)"})
        warnings.append("CUDA driver not detected on this host.")
    else:
        arch = gpu.get("arch")
        if arch not in CUDA_TUNING_ARCHES:
            raise HybridAFDError(
                "ERR_CUDA_ARCH",
                f"Unsupported GPU compute capability '{arch}' (HybridAFD requires Blackwell sm_120 or sm_121).",
                details={"gpu": gpu},
            )
        detected_gpus = int(gpu.get("gpus") or 0)
        required_local_gpus = 1 if is_multihost_tp2 else requested_gpus
        if detected_gpus < required_local_gpus:
            raise HybridAFDError(
                "ERR_CUDA_ARCH",
                f"{slug} with --gpus {requested_gpus} requires {required_local_gpus} local CUDA device(s) on this host (detected {detected_gpus}).",
                details={"gpu": gpu, "requested_gpus": requested_gpus, "required_local_gpus": required_local_gpus},
            )
        checks.append({"check": "cuda_arch", "status": "PASS", "detail": f"{gpu['gpus']}x {', '.join(gpu['names'])} ({arch})"})
        raw_vram = float(gpu.get("total_vram_gib") or 0.0)
        vram = round(raw_vram * (required_local_gpus / detected_gpus), 1) if (detected_gpus > required_local_gpus and raw_vram > 0) else raw_vram
        per_host_est_gib = round(est_gpu_gib / 2.0, 1) if is_multihost_tp2 else est_gpu_gib
        n_local_gpus = max(1, required_local_gpus)
        per_gpu_vram = (vram / n_local_gpus) if vram > 0 else 0.0
        vram_cap_gib = (n_local_gpus * max(per_gpu_vram * 0.94, per_gpu_vram - 4.0)) if vram > 0 else 0.0
        if vram > 0 and per_host_est_gib > vram_cap_gib:
            raise HybridAFDError(
                "ERR_VRAM_CAP",
                f"Estimated GPU weights ({per_host_est_gib:.1f} GiB for {stats['local_moe_layers']} local MoE layers) exceed usable VRAM cap ({vram_cap_gib:.1f} / {vram:.1f} GiB).",
                details={"est_gpu_gib": per_host_est_gib, "vram_gib": vram, "vram_cap_gib": round(vram_cap_gib, 2), "local_layers": local_layers, "rank1_local_layers": rank1_local_layers},
            )
        checks.append({"check": "vram", "status": "PASS", "detail": f"{per_host_est_gib:.1f} / {vram:.1f} GiB"})

    # Soft WARN: WSL2 environment ONLY when actually running under WSL2 (never on native Linux /mnt/...)
    if _is_wsl2():
        wsl_distro = os.environ.get("WSL_DISTRO_NAME") or "WSL2"
        weights_str = str(weights_dir)
        if weights_str.startswith("/mnt/"):
            msg = (
                f"WSL2 detected ({wsl_distro}) with weights under {weights_str}: "
                "move checkpoints onto WSL2 Linux ext4 (e.g. ~/models, never /mnt/c) and set networkingMode=mirrored in %USERPROFILE%\\.wslconfig."
            )
        else:
            msg = (
                f"WSL2 environment detected ({wsl_distro}): experimental/untested — "
                "ensure networkingMode=mirrored in %USERPROFILE%\\.wslconfig and keep checkpoints on Linux ext4 (never /mnt/c)."
            )
        warnings.append(msg)
        checks.append({"check": "wsl2", "status": "WARN", "detail": msg})

    # Soft WARN: link speed < 10GbE
    link_gbps = gpu.get("link_gbps")
    if link_gbps is not None and link_gbps < 10.0:
        msg = f"Local NIC link speed is {link_gbps:.1f} GbE (< 10 GbE recommended for full overlap)."
        warnings.append(msg)
        checks.append({"check": "link_speed", "status": "WARN", "detail": msg})

    checks.append({"check": "wire_format", "status": "PASS", "detail": "bf16 (lossless)"})

    # 4. Live TCP worker handshake probe (AFD_OP_HELLO + AFD_OP_MODEL_INFO + AFD_OP_PING)
    worker_probe: dict[str, Any] | None = None
    worker_peer1_probe: dict[str, Any] | None = None
    if not skip_probe:
        magic = _wire_magic_for_model(model)
        worker_probe = worker_probe_fn(worker_host, worker_port, magic=magic, token=worker_token)
        checks.append({
            "check": "worker_handshake",
            "status": "PASS",
            "detail": f"AFD_OP_HELLO OK (v{worker_probe['wire_version']}), RTT={worker_probe['rtt_ms']:.2f} ms",
        })
        mi = worker_probe.get("model_info") or {}
        if mi and (int(mi.get("cap_flags", 0)) & AFD_CAP_PROBE_ONLY):
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Mac worker at {worker_host}:{worker_port} advertises AFD_CAP_PROBE_ONLY (`--probe-only` daemon); refusing to launch `{slug}` coordinator.",
                fix=f"Restart the Mac worker with `./hybridafd worker --model {slug} --weights <mac-weights-dir>` (without `--probe-only`).",
                details={"worker": f"{worker_host}:{worker_port}", "probe_only": True, "cap_flags": int(mi.get("cap_flags", 0))},
            )
        _validate_worker_model(mi, model, remote_quant or local_quant_slug, 0)
        if dual_quant_active:
            if not mi["cap_flags"] & AFD_CAP_EXPERT_CONTRACT or not mi["cap_flags"] & AFD_CAP_AUTH_REQUIRED:
                raise HybridAFDError("ERR_WORKER_UNREACHABLE", "Experimental dual-quant requires worker checkpoint evidence.")
            expert_contract.verify(weights_dir, slug, AFD_QUANT_NAME_TO_ID[local_quant_slug],
                                         AFD_QUANT_NAME_TO_ID[remote_quant], stats["remote_layer_indices"],
                                         mi.get("expert_contract"))
            checks.append({"check": "dual_quant", "status": "PASS",
                           "detail": f"experimental CUDA={local_quant_slug} + Mac={remote_quant}, lossless BF16 wire, checkpoint verified"})
        if float(worker_probe.get("rtt_ms", 0.0)) > 1.0:
            msg = f"Mac worker TCP RTT is {worker_probe['rtt_ms']:.2f} ms (> 1.0 ms); check direct 10GbE / switch hops."
            warnings.append(msg)
            checks.append({"check": "worker_rtt", "status": "WARN", "detail": msg})
        if is_dual_striped and peer1_host and peer1_port:
            if mi and (int(mi.get("cap_flags", 0)) & AFD_CAP_DUAL_STRIPED) == 0:
                raise HybridAFDError(
                    "ERR_WORKER_UNREACHABLE",
                    f"Rank 0 Mac worker {worker_host}:{worker_port} does not advertise AFD_CAP_DUAL_STRIPED (launch with --ep-world 2 --link-topology {link_topology}).",
                )
            worker_peer1_probe = worker_probe_fn(peer1_host, peer1_port, magic=magic, token=worker_token)
            checks.append({
                "check": "worker_peer1_handshake",
                "status": "PASS",
                "detail": f"Rank 1 AFD_OP_HELLO OK (v{worker_peer1_probe['wire_version']}), RTT={worker_peer1_probe['rtt_ms']:.2f} ms",
            })
            mi1 = worker_peer1_probe.get("model_info") or {}
            if mi1 and (int(mi1.get("cap_flags", 0)) & AFD_CAP_PROBE_ONLY):
                raise HybridAFDError(
                    "ERR_WORKER_UNREACHABLE",
                    f"Rank 1 Mac worker at {peer1_host}:{peer1_port} advertises AFD_CAP_PROBE_ONLY (`--probe-only` daemon); refusing to launch `{slug}` coordinator.",
                    fix=f"Restart Rank 1 Mac worker with `./hybridafd worker --model {slug} --weights <mac-weights-dir> --ep-world 2 --ep-rank 1`.",
                    details={"worker": f"{peer1_host}:{peer1_port}", "probe_only": True, "cap_flags": int(mi1.get("cap_flags", 0))},
                )
            _validate_worker_model(mi1, model, remote_quant or local_quant_slug, 1)
            for key in ("hidden_dim", "inter_dim", "num_experts", "topk", "total_layers", "fp4_mode"):
                if mi[key] != mi1[key]:
                    raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Mac worker ranks disagree on {key}.")
            if mi1 and (int(mi1.get("cap_flags", 0)) & AFD_CAP_DUAL_STRIPED) == 0:
                raise HybridAFDError(
                    "ERR_WORKER_UNREACHABLE",
                    f"Rank 1 Mac worker {peer1_host}:{peer1_port} does not advertise AFD_CAP_DUAL_STRIPED (launch with --ep-world 2 --ep-rank 1 --link-topology {link_topology}).",
                )

    if strict and warnings:
        raise HybridAFDError(
            "ERR_STRICT_WARNING",
            f"--strict escalated {len(warnings)} warning(s) to failure: {warnings[0]}",
            details={"warnings": warnings, "checks": checks},
        )

    strict_silicon = bool(getattr(args, "strict_silicon", False))
    if strict_silicon and gpu.get("driver_ok") and run_fn is subprocess.run:
        try:
            import sys as _sys
            _ft_src = REPO_ROOT / "packages" / "fabrictune" / "src"
            if _ft_src.is_dir() and str(_ft_src) not in _sys.path:
                _sys.path.insert(0, str(_ft_src))
            from fabrictune.gut_check import check_silicon_health
            from fabrictune.hw_probe import probe_cuda_silicon

            _srec, _ = probe_cuda_silicon(skip_nvme=True)
            _sgc = check_silicon_health(_srec, strict=True)
            if _sgc.get("strict_fail"):
                raise HybridAFDError(
                    "ERR_STRICT_WARNING",
                    f"--strict-silicon failed: {_sgc.get('summary', 'silicon degraded >15% below SKU floor')}",
                    details={"silicon_gut_check": _sgc},
                )
            checks.append({"check": "silicon_gut_check", "status": _sgc.get("status", "OK"), "detail": _sgc.get("summary", "OK")})
        except HybridAFDError:
            raise
        except Exception as exc:
            checks.append({"check": "silicon_gut_check", "status": "WARN", "detail": f"probe skipped: {exc}"})

    # Assemble coordinator command & environment (API key & worker token strictly via env, never ps-visible argv!)
    no_drafts = bool(getattr(args, "no_drafts", False))
    drafter_dir = getattr(args, "drafter", None)
    if no_drafts and drafter_dir:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "`--no-drafts` cannot be combined with `--drafter`.",
            fix="Omit `--drafter` when launching with `--no-drafts`.",
        )
    if is_multihost_tp2 and tp_rank == 1:
        argv = [str(binary)]
    else:
        argv = [
            str(binary),
            "serve",
            str(weights_dir),
            "--host", host,
            "--port", str(port),
            "--no-update-check",
        ]
        if getattr(args, "no_thinking", False):
            argv.append("--no-thinking")
        if vision_requested_split:
            argv.append("--vision")
        auto_drafter_file = caps.get("auto_drafter_file")
        if no_drafts:
            argv.append("--no-drafts")
        elif drafter_dir:
            argv.extend(["--drafter", str(Path(drafter_dir).expanduser())])
        elif isinstance(auto_drafter_file, str) and auto_drafter_file and (weights_dir / auto_drafter_file).is_file():
            argv.extend(["--drafter", str(weights_dir)])
        context_val = getattr(args, "context", None)
        if context_val is None and lock_defaults.get("context") is not None:
            context_val = lock_defaults["context"]
        if context_val is not None:
            argv.extend(["--context", str(int(context_val))])
        parallel_val = getattr(args, "parallel", None)
        if parallel_val is None and lock_defaults.get("parallel") is not None:
            parallel_val = lock_defaults["parallel"]
        if parallel_val is not None:
            argv.extend(["--parallel", str(int(parallel_val))])

    env_vars: dict[str, str] = {
        "HYBRIDAFD_WIRE_FP8": "0",
        "AFD_FP8_WIRE": "0",
    }
    if worker_token:
        env_vars["HYBRIDAFD_TOKEN"] = worker_token
    if api_key:
        env_vars["HYBRIDAFD_API_KEY"] = api_key
    if unsafe_no_auth:
        env_vars["HYBRIDAFD_ALLOW_UNAUTHENTICATED_LAN"] = "1"
        env_vars["HYBRIDAFD_UNSAFE_NO_AUTH"] = "1"

    # C7 + PR 1.3 Rule 3: Wire shipped CUDA tuning table (sm_120 / sm_121) when declared unless overridden
    cuda_tuning_quant = caps.get("cuda_tuning_quant")
    if isinstance(cuda_tuning_quant, str) and cuda_tuning_quant and not os.environ.get("HYBRIDAFD_TUNING_JSON"):
        detected_arch = gpu.get("arch") if gpu.get("driver_ok") else None
        if detected_arch not in CUDA_TUNING_ARCHES:
            detected_arch = "sm_121" if _platform.machine().lower() in ("aarch64", "arm64") else "sm_120"
        tuning_cand = REPO_ROOT / "tuning" / f"{detected_arch}_{cuda_tuning_quant}.json"
        if tuning_cand.is_file():
            env_vars["HYBRIDAFD_TUNING_JSON"] = str(tuning_cand)

    is_afd_inproc = bool(caps.get("afd_inproc", False))
    multi_rank = (not is_afd_inproc) and requested_gpus == 2
    rank0_env_extra: dict[str, str] = {}
    rank1_env_extra: dict[str, str] = {}
    rank1_argv: list[str] | None = None

    if is_afd_inproc:
        env_vars.update({
            "AFD_PEER_HOST": worker_host,
            "AFD_PEER_PORT": str(worker_port),
            "AFD_LOCAL_LAYERS": str(local_layers),
            "AFD_TP_SIZE": str(requested_gpus),
            "AFD_LINK_TOPOLOGY": engine_topology,
            "AFD_DSPARK_BLOCK": str(dspark_block if dspark_block is not None else default_dspark_block),
            "AFD_DSPARK_POLICY": dspark_policy or str(cap_dspark_policy or "adaptive"),
            "AFD_STATS_PORT": str(stats_port if stats_port is not None else default_stats_port(port)),
            "AFD_STATS_BIND_LAN": "1" if (not _is_loopback(host) and bool(api_key)) else "0",
        })
        if supports_engram_offload:
            env_vars["AFD_ENGRAM_OFFLOAD"] = engram_offload or "auto"
        drafter_dir_env = caps.get("drafter_dir_env")
        if isinstance(drafter_dir_env, str) and drafter_dir_env and drafter_dir:
            env_vars[drafter_dir_env] = str(Path(drafter_dir).expanduser())
        if no_drafts:
            env_vars["AFD_NO_MTP"] = "1"
            env_vars["TF_AFD_NO_MTP"] = "1"
        if is_multihost_tp2:
            env_vars["AFD_TP_RANK"] = str(tp_rank)
            env_vars["AFD_TP_MASTER"] = str(tp_master)
            env_vars["AFD_TP_PORT"] = str(tp_port)
            if worker_token:
                env_vars["AFD_TP_TOKEN"] = worker_token
            if tp_rank == 1:
                env_vars["AFD_CKPT_DIR"] = str(weights_dir)
                if getattr(args, "context", None) is not None:
                    env_vars["AFD_MAX_CONTEXT"] = str(int(args.context))
                if getattr(args, "parallel", None) is not None:
                    env_vars["AFD_MAX_SLOTS"] = str(int(args.parallel))
        if dspark_min_k is not None:
            env_vars["AFD_DSPARK_MIN_K"] = str(dspark_min_k)
        if peer1_host:
            env_vars["AFD_PEER1_HOST"] = peer1_host
        if peer1_port is not None:
            env_vars["AFD_PEER1_PORT"] = str(peer1_port)
        if nic0_iface:
            env_vars["AFD_NIC0_IFACE"] = str(nic0_iface)
        if nic0_src_ip:
            env_vars["AFD_NIC0_SRC_IP"] = str(nic0_src_ip)
        if nic1_iface:
            env_vars["AFD_NIC1_IFACE"] = str(nic1_iface)
        if nic1_src_ip:
            env_vars["AFD_NIC1_SRC_IP"] = str(nic1_src_ip)
    else:
        env_vars.update({
            "TF_AFD_REMOTE": f"{worker_host}:{worker_port}",
            "TF_AFD_LOCAL_LAYERS": str(local_layers),
            "TF_AFD_FP8_WIRE": "0",
        })
        if local_layer_mask:
            env_vars["TF_AFD_LOCAL_LAYER_MASK"] = local_layer_mask
        if rank1_local_layers is not None and rank1_local_layers > local_layers:
            env_vars["TF_AFD_RANK1_LOCAL_LAYERS"] = str(rank1_local_layers)
        if no_drafts:
            env_vars["TF_AFD_NO_MTP"] = "1"
            no_drafts_env = caps.get("no_drafts_env")
            if isinstance(no_drafts_env, dict):
                for k, v in no_drafts_env.items():
                    env_vars[str(k)] = str(v)
        default_env = caps.get("default_env")
        if isinstance(default_env, dict):
            for k, v in default_env.items():
                env_vars[str(k)] = os.environ.get(str(k), str(v))
        if bool(caps.get("allow_remote_mxfp8_env", False)) and (local_layer_mask or local_layers == 0):
            env_vars["TF_AFD_ALLOW_REMOTE_MXFP8"] = os.environ.get("TF_AFD_ALLOW_REMOTE_MXFP8", "1")
        if bool(caps.get("afd_worker_env", False)):
            env_vars["AFD_WORKER"] = f"{worker_host}:{worker_port}"
            env_vars["AFD_LOCAL_LAYERS"] = str(local_layers)
            if local_layer_mask:
                env_vars["AFD_LOCAL_LAYER_MASK"] = hex(sum(1 << i for i in stats["local_layer_indices"]))
        if supports_ple_offload:
            env_vars["AFD_PLE_OFFLOAD"] = ple_offload or "auto"
        if remote_quant is not None:
            env_vars["AFD_REMOTE_QUANT"] = remote_quant
        if supports_engram_offload:
            env_vars["AFD_ENGRAM_OFFLOAD"] = engram_offload or "auto"
            engram_mode_env = caps.get("engram_mode_env")
            if isinstance(engram_mode_env, str) and engram_mode_env and engram_offload in ("rtx_ram", "nvme", "l14_nvme"):
                env_vars[engram_mode_env] = "resident" if engram_offload == "rtx_ram" else "nvme"
        if multi_rank:
            nccl_id = _pick_nccl_comm_id(dry_run)
            dev0, dev1 = _resolve_tp2_devices()
            rank_prefix = str(caps.get("tp_rank_env_prefix") or "TF_NEMOTRON")
            env_vars[f"{rank_prefix}_WORLD"] = "2"
            env_vars["NCCL_COMM_ID"] = nccl_id
            rank0_env_extra = {f"{rank_prefix}_RANK": "0", "CUDA_VISIBLE_DEVICES": dev0}
            rank1_env_extra = {f"{rank_prefix}_RANK": "1", "CUDA_VISIBLE_DEVICES": dev1}
            rank1_argv = [
                str(binary),
                "serve",
                str(weights_dir),
                "--no-update-check",
            ]
            if no_drafts:
                rank1_argv.append("--no-drafts")
            elif drafter_dir:
                rank1_argv.extend(["--drafter", str(Path(drafter_dir).expanduser())])
            if context_val is not None:
                rank1_argv.extend(["--context", str(int(context_val))])
            if parallel_val is not None:
                rank1_argv.extend(["--parallel", str(int(parallel_val))])

    def _redact_env(d: dict[str, str]) -> dict[str, str]:
        return {k: ("<redacted>" if ("TOKEN" in k or "API_KEY" in k) else v) for k, v in d.items()}

    if getattr(args, "fp8_weights", None):
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "`--fp8-weights` is only supported with `--standalone` (for split mode, pass the FP8 checkpoint to `./hybridafd worker` on Mac).",
        )
    split_env_unset = [k for k in ("AFD_LOCAL_LAYER_MASK", "TF_AFD_LOCAL_LAYER_MASK", "TF_AFD_LOCAL_MASK", "AFD_FP8_WIRE", "AFD_LOCAL_FP8_WEIGHTS_DIR")
                       if k not in env_vars]
    if not getattr(args, "drafter", None):
        split_env_unset.append("AFD_DRAFTER")
    if remote_quant is None:
        split_env_unset.append("AFD_REMOTE_QUANT")

    payload: dict[str, Any] = {
        "ok": True,
        "mode": "dry_run" if dry_run else "running",
        "execution_topology": "split",
        "model": slug,
        "remote_quant": remote_quant or local_quant_slug,
        "dual_quant": dual_quant_active,
        "experimental": dual_quant_active,
        "local_quant": local_quant_slug,
        "gpus": requested_gpus,
        "multi_rank": multi_rank,
        "local_layers": local_layers,
        "local_layer_mask": local_layer_mask,
        "rank1_local_layers": rank1_local_layers,
        "local_moe_layers": stats["local_moe_layers"],
        "remote_moe_layers": stats["remote_moe_layers"],
        "listen": (f"tp-rank1://{tp_master}:{tp_port}" if tp_rank == 1 else f"http://{host}:{port}"),
        "stats_port": stats_port,
        "worker": (f"{worker_host}:{worker_port}" if worker_host else None),
        "worker_peer1": f"{peer1_host}:{peer1_port}" if (peer1_host and peer1_port) else None,
        "tp_rank": tp_rank,
        "tp_master": tp_master,
        "link_topology": link_topology,
        "engine_link_topology": engine_topology,
        "dspark_block": dspark_block if dspark_block is not None else (int(cap_dspark_block) if cap_dspark_block is not None else None),
        "dspark_policy": dspark_policy if dspark_policy is not None else (str(cap_dspark_policy) if cap_dspark_policy is not None else None),
        "engram_offload": engram_offload or ("auto" if (supports_engram_offload or float(model.get("engram_gib") or 0.0) > 0.0) else None),
        "wire_format": "bf16 (lossless)",
        "auth": "api_key (env: HYBRIDAFD_API_KEY)" if api_key else ("loopback" if _is_loopback(host) else "none (unsafe)"),
        "worker_probe": worker_probe,
        "worker_peer1_probe": worker_peer1_probe,
        "checks": checks,
        "warnings": warnings,
        "env": _redact_env(env_vars),
        "env_unset": split_env_unset,
        "inherited_overrides": _collect_inherited_overrides(),
        "command": argv,
    }
    if multi_rank and rank1_argv is not None:
        payload["rank0_env"] = _redact_env({**env_vars, **rank0_env_extra})
        payload["rank1_env"] = _redact_env({**env_vars, **rank1_env_extra})
        payload["rank0_command"] = argv
        payload["rank1_command"] = rank1_argv

    if dry_run:
        return payload

    if not getattr(args, "json", False):
        print(format_serve_human(payload), flush=True)
        payload["_banner_printed"] = True

    run_env = os.environ.copy()
    for k in split_env_unset:
        run_env.pop(k, None)
    run_env.update(env_vars)
    lib_dir = str(REPO_ROOT / ".build" / "lib")
    if Path(lib_dir).is_dir():
        cur_ld = run_env.get("LD_LIBRARY_PATH", "")
        run_env["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur_ld}" if cur_ld else lib_dir

    if multi_rank and rank1_argv is not None:
        r0_env = {**run_env, **rank0_env_extra}
        r1_env = {**run_env, **rank1_env_extra}
        if run_fn is subprocess.run:
            payload["returncode"] = _run_two_rank_processes(rank1_argv, r1_env, argv, r0_env)
        else:
            p1 = run_fn(rank1_argv, env=r1_env, check=False)
            p0 = run_fn(argv, env=r0_env, check=False)
            payload["returncode"] = getattr(p0, "returncode", 0) or getattr(p1, "returncode", 0)
        return payload

    if run_fn is subprocess.run and not getattr(args, "json", False):
        os.execvpe(argv[0], argv, run_env)
    proc = run_fn(argv, env=run_env, check=False)
    payload["returncode"] = getattr(proc, "returncode", 0)
    return payload


def format_serve_human(payload: dict[str, Any]) -> str:
    prefix = "[dry-run] " if payload.get("mode") == "dry_run" else ""
    topo = payload.get("execution_topology", "split")
    if topo in ("standalone_gpu", "standalone_mac"):
        host_lbl = "Apple Silicon Metal 4 Standalone" if topo == "standalone_mac" else "Linux CUDA Standalone"
        lines = [
            f"{prefix}HybridAFD {host_lbl} — {payload['model']} (K={payload['local_layers']}/{payload['local_layers']} local, 0 remote)",
            f"  API    : {payload['listen']} (auth={payload['auth']})",
            f"  PLE    : {payload.get('ple_offload', 'auto')}",
        ]
        if payload.get("drafter"):
            lines.append(f"  Drafter: {payload['drafter']}")
        for c in payload.get("checks", []):
            lines.append(f"  [{c['status']:4s}] {c['check']}: {c['detail']}")
        return "\n".join(lines)
    k_str = (
        f"K0={payload['local_layers']}/K1={payload['rank1_local_layers']}"
        if payload.get("rank1_local_layers")
        else f"K={payload['local_layers']}"
    )
    tp_str = f", TP={payload['gpus']}" if int(payload.get("gpus") or 1) > 1 else ""
    lines = [
        f"{prefix}HybridAFD GPU Coordinator — {payload['model']} ({k_str}{tp_str})",
        f"  API    : {payload['listen']} (auth={payload['auth']})",
        f"  Worker : {payload['worker']} (TCP-only, wire={payload['wire_format']})",
    ]
    if payload.get("stats_port"):
        sp = payload["stats_port"]
        env_p = payload.get("env") if isinstance(payload.get("env"), dict) else {}
        s_host = "0.0.0.0" if env_p.get("AFD_STATS_BIND_LAN") == "1" else "127.0.0.1"
        model_slug = payload.get("model") or "model"
        lines.append(
            f"  Stats  : http://{s_host}:{sp}/afd_stats (telemetry sidecar; `./hybridafd monitor --model {model_slug}`)"
        )
    for c in payload.get("checks", []):
        lines.append(f"  [{c['status']:4s}] {c['check']}: {c['detail']}")
    return "\n".join(lines)
