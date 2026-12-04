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
import os
import signal
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from cli.catalog import Catalog, REPO_ROOT, model_layer_stats, model_local_layer_bounds
from cli.download_cmd import validate_local_weights
from cli.errors import HybridAFDError
from cli.ports import (
    DEFAULT_API_PORT,
    DEFAULT_TP_PORT,
    DEFAULT_WORKER_PORT,
    default_stats_port,
)

VALID_LINK_TOPOLOGIES = ("single_10gbe", "dual_10gbe_striped", "single_40g_usb4", "dual_40g_usb4")


def _engine_link_topology(link_topology: str) -> str:
    """Map user-facing link topology label onto the engine wire protocol topology."""
    if link_topology in ("dual_10gbe_striped", "dual_40g_usb4"):
        return "dual_10gbe_striped"
    return "single_10gbe"

AFD_PROTO_VERSION = 1
AFD_WIRE_MAGIC = 0x41464431  # "AFD1" (universal FP4/MXFP4)
AFD_WIRE_MAGIC_AFFINE = 0x41464432  # "AFD2" (affine quantized)
AFD_WIRE_MAGIC_EP_EXT = 0x41464433  # "AFD3" (extended EP/FP4)

AFD_OP_HEALTH = 1
AFD_OP_PING = 4
AFD_OP_MODEL_INFO = 6
AFD_OP_HELLO = 8

HDR_FMT = "<IHHII"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 16 bytes
HELLO_RESP_FMT = "<II"
HELLO_RESP_SIZE = struct.calcsize(HELLO_RESP_FMT)  # 8 bytes
MODEL_INFO_FMT = "<8I"
MODEL_INFO_SIZE = struct.calcsize(MODEL_INFO_FMT)  # 32 bytes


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
    qfam = model.get("quant_family", "mxfp4")
    if qfam == "affine8":
        return AFD_WIRE_MAGIC_AFFINE
    if qfam == "affine4" or model["slug"] == "minimax-m3-nvfp4":
        return AFD_WIRE_MAGIC_EP_EXT
    return AFD_WIRE_MAGIC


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
        )

    try:
        sock.settimeout(timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        # 1. AFD_OP_HELLO
        tok_bytes = (token or "").encode("utf-8")
        hdr = struct.pack(HDR_FMT, magic, AFD_OP_HELLO, 0, 1, len(tok_bytes))
        sock.sendall(hdr + tok_bytes)
        rmagic, rop, _rflags, _rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(sock, HDR_SIZE))
        if rmagic != magic or rop != AFD_OP_HELLO or rlen < HELLO_RESP_SIZE:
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
        if rmagic != magic or rop != AFD_OP_MODEL_INFO or rlen < MODEL_INFO_SIZE:
            if rlen > 0:
                _recv_exact(sock, rlen)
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
        }

        # 3. AFD_OP_PING RTT (average of 3 pings)
        rtts_ms: list[float] = []
        for seq in (3, 4, 5):
            t0 = time.perf_counter()
            sock.sendall(struct.pack(HDR_FMT, magic, AFD_OP_PING, 0, seq, 0))
            rmagic, rop, _rflags, _rseq, rlen = struct.unpack(HDR_FMT, _recv_exact(sock, HDR_SIZE))
            if rlen > 0:
                _recv_exact(sock, rlen)
            t1 = time.perf_counter()
            if rmagic != magic or rop != AFD_OP_PING:
                raise HybridAFDError(
                    "ERR_WORKER_UNREACHABLE",
                    f"Unexpected reply to AFD_OP_PING from {host}:{port} (op={rop}).",
                )
            rtts_ms.append((t1 - t0) * 1000.0)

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
        )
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


def resolve_coordinator_binary(model: dict[str, Any], explicit_bin: str | None = None) -> Path:
    if explicit_bin:
        return Path(explicit_bin).expanduser()
    bin_name = "hybridafd-dsv41-server" if model["slug"] == "deepseek-v41-flash" else "hybridafd-server"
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
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid port in --worker '{raw}'.")
        return host.strip(), port
    return raw.strip(), default_port


def run_serve_cmd(
    args: Any,
    *,
    catalog: Catalog | None = None,
    gpu_probe_fn: Any = probe_gpu_local,
    worker_probe_fn: Any = probe_worker_tcp,
    run_fn: Any = subprocess.run,
) -> dict[str, Any]:
    """Execute `./hybridafd serve` on the Linux GPU coordinator host."""
    cat = catalog or Catalog.load()
    model = cat.get_model(args.model)
    slug = model["slug"]
    layers = int(model["layers"])

    local_layers = int(
        args.local_layers if args.local_layers is not None else model.get("default_local_layers", 0)
    )
    rank1_raw = getattr(args, "rank1_local_layers", None)
    rank1_local_layers = int(rank1_raw) if rank1_raw is not None else None
    gpus_raw = getattr(args, "gpus", None)
    if gpus_raw is not None:
        requested_gpus = int(gpus_raw)
    elif rank1_local_layers is not None and rank1_local_layers > local_layers:
        requested_gpus = 2
    elif slug == "deepseek-v41-flash":
        requested_gpus = 2
    else:
        requested_gpus = 1

    tp_rank_raw = getattr(args, "tp_rank", None)
    tp_rank: int | None = int(tp_rank_raw) if tp_rank_raw is not None else None
    tp_master = getattr(args, "tp_master", None)
    tp_port = int(getattr(args, "tp_port", DEFAULT_TP_PORT) or DEFAULT_TP_PORT)
    is_multihost_tp2 = tp_rank is not None
    if is_multihost_tp2:
        if slug != "deepseek-v41-flash":
            raise HybridAFDError("ERR_INVALID_ARGS", f"--tp-rank is currently supported for deepseek-v41-flash (got {slug}).")
        if tp_rank not in (0, 1):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--tp-rank must be 0 or 1 (got {tp_rank}).")
        if not tp_master:
            raise HybridAFDError("ERR_INVALID_ARGS", "--tp-rank requires --tp-master <rank0-ipv4>.")
        requested_gpus = 2

    if requested_gpus not in (1, 2):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--gpus must be 1 or 2 (got {requested_gpus}).")
    if slug == "qwen35-122b-q8" and requested_gpus > 1:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"{slug} runs on 1 CUDA GPU (--gpus 1); tensor-parallel ranks are not supported for this model.",
        )

    if rank1_local_layers is not None and slug != "nemotron-3-super-120b-nvfp4":
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--rank1-local-layers is not supported for {slug}.",
        )
    if rank1_local_layers is not None and requested_gpus < 2:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "--rank1-local-layers requires 2 local GPUs (--gpus 2).",
        )

    stats = model_layer_stats(model, local_layers, rank1_local_layers)
    backbone_layers = stats["backbone_layers"]
    min_k, max_k = model_local_layer_bounds(model)
    if local_layers < min_k or stats["remote_start_layer"] > max_k:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--local-layers {local_layers} / --rank1-local-layers {stats['rank1_local_layers']} out of engine-supported range [{min_k}, {max_k}] for {slug}.",
        )
    if stats["remote_start_layer"] >= backbone_layers or stats["remote_moe_layers"] < 1:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--local-layers {local_layers} / --rank1-local-layers {stats['rank1_local_layers']} must leave at least 1 remote MoE layer on Mac (backbone 0..{backbone_layers - 1}).",
        )

    dry_run = bool(getattr(args, "dry_run", False))
    strict = bool(getattr(args, "strict", False))
    skip_probe = bool(getattr(args, "skip_worker_probe", False))
    unsafe_no_auth = bool(getattr(args, "unsafe_no_auth", False))

    host = str(getattr(args, "host", "127.0.0.1") or "127.0.0.1")
    port = int(getattr(args, "port", DEFAULT_API_PORT) or DEFAULT_API_PORT)
    if not (1 <= port <= 65535):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--port must be in 1..65535 (got {port}).")
    stats_port: int | None = None
    if slug == "deepseek-v41-flash":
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

    worker_raw = getattr(args, "worker", None)
    if not worker_raw:
        if is_multihost_tp2 and tp_rank == 1:
            worker_raw = f"127.0.0.1:{DEFAULT_WORKER_PORT}"
            skip_probe = True
        else:
            raise HybridAFDError("ERR_INVALID_ARGS", "Missing required `--worker <mac-ip:port>` argument.")
    default_wport = 29951 if slug == "minimax-m3-nvfp4" else DEFAULT_WORKER_PORT
    worker_host, worker_port = parse_worker_addr(worker_raw, default_wport)
    worker_token = getattr(args, "token", None) or os.environ.get("HYBRIDAFD_TOKEN")
    if is_multihost_tp2 and not _is_loopback(str(tp_master)) and not worker_token:
        raise HybridAFDError(
            "ERR_AUTH_REQUIRED",
            f"Multi-host TP=2 control channel on {tp_master}:{tp_port} requires `--token` / `HYBRIDAFD_TOKEN`.",
            fix="Export HYBRIDAFD_TOKEN='<shared-secret>' on both DGX Spark hosts and the Mac worker.",
        )

    link_topology = str(getattr(args, "link_topology", "single_10gbe") or "single_10gbe")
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
        if slug != "deepseek-v41-flash":
            raise HybridAFDError("ERR_INVALID_ARGS", f"--link-topology {link_topology} is currently supported for deepseek-v41-flash (got {slug}).")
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
    eff_block = dspark_block if dspark_block is not None else 7
    if dspark_min_k is not None and not (1 <= dspark_min_k <= eff_block):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--dspark-min-k must be in 1..{eff_block} (got {dspark_min_k}).")
    engram_offload_raw = getattr(args, "engram_offload", None)
    engram_offload: str | None = str(engram_offload_raw) if engram_offload_raw is not None else None
    if engram_offload is not None and engram_offload not in ("auto", "rtx_ram", "nvme", "l14_nvme"):
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--engram-offload must be auto, rtx_ram, nvme, or l14_nvme (got {engram_offload!r}).",
        )

    weights_raw = getattr(args, "weights", None)
    if not weights_raw:
        raise HybridAFDError("ERR_INVALID_ARGS", "Missing required `--weights <dir>` argument.")
    weights_dir = Path(weights_raw).expanduser()
    if is_multihost_tp2 and tp_rank == 1 and not getattr(args, "binary", None):
        binary = REPO_ROOT / ".build" / "bin" / "hybridafd-dsv41-rank1"
        if not binary.exists():
            alt = Path("/opt/hybridafd/bin/hybridafd-dsv41-rank1")
            if alt.exists():
                binary = alt
    else:
        binary = resolve_coordinator_binary(model, getattr(args, "binary", None))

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

    # 2. Weights check (including prepared DeepSeek-V4.1-Flash GPU layout & Engram tables)
    if weights_dir.exists():
        wval = validate_local_weights(weights_dir, model, "gpu")
        if slug == "deepseek-v41-flash":
            _validate_dsv41_gpu_layout(weights_dir, local_layers)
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
    drafter = model.get("drafter")
    drafter_gib = float(drafter["gib"]) if isinstance(drafter, dict) and getattr(args, "drafter", None) else 0.0
    est_gpu_gib = round(float(model["base_coord_gib"]) + drafter_gib + stats["local_moe_layers"] * float(model["per_layer_gib"]), 1)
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
        if arch not in ("sm_120", "sm_121"):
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
        vram = float(gpu.get("total_vram_gib") or 0.0)
        per_host_est_gib = round(est_gpu_gib / 2.0, 1) if is_multihost_tp2 else est_gpu_gib
        if vram > 0 and per_host_est_gib > vram * 0.94:
            raise HybridAFDError(
                "ERR_VRAM_CAP",
                f"Estimated GPU weights ({per_host_est_gib:.1f} GiB for {stats['local_moe_layers']} local MoE layers) exceed 94% of detected VRAM ({vram:.1f} GiB).",
                details={"est_gpu_gib": per_host_est_gib, "vram_gib": vram, "local_layers": local_layers, "rank1_local_layers": rank1_local_layers},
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
        if mi.get("total_layers") and int(mi["total_layers"]) not in (layers, backbone_layers):
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"Model layer mismatch: coordinator expects {backbone_layers} layers ({slug}), Mac worker reports {mi['total_layers']} layers.",
                details={"expected_layers": backbone_layers, "worker_model_info": mi},
            )
        if float(worker_probe.get("rtt_ms", 0.0)) > 1.0:
            msg = f"Mac worker TCP RTT is {worker_probe['rtt_ms']:.2f} ms (> 1.0 ms); check direct 10GbE / switch hops."
            warnings.append(msg)
            checks.append({"check": "worker_rtt", "status": "WARN", "detail": msg})
        if is_dual_striped and peer1_host and peer1_port:
            if mi and (int(mi.get("cap_flags", 0)) & 0x20) == 0:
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
            if mi1 and (int(mi1.get("cap_flags", 0)) & 0x20) == 0:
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

    # Assemble coordinator command & environment (API key & worker token strictly via env, never ps-visible argv!)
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
        drafter_dir = getattr(args, "drafter", None)
        if drafter_dir:
            argv.extend(["--drafter", str(Path(drafter_dir).expanduser())])
        context_val = getattr(args, "context", None)
        if context_val is not None:
            argv.extend(["--context", str(int(context_val))])
        parallel_val = getattr(args, "parallel", None)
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

    # C7: Wire shipped CUDA tuning table (sm_120 / sm_121) automatically unless user overrides HYBRIDAFD_TUNING_JSON
    if slug == "deepseek-v41-flash" and not os.environ.get("HYBRIDAFD_TUNING_JSON"):
        detected_arch = gpu.get("arch") if gpu.get("driver_ok") else None
        if detected_arch not in ("sm_120", "sm_121"):
            import platform as _plat
            detected_arch = "sm_121" if _plat.machine().lower() in ("aarch64", "arm64") else "sm_120"
        tuning_cand = REPO_ROOT / "tuning" / f"{detected_arch}_mxfp4.json"
        if tuning_cand.is_file():
            env_vars["HYBRIDAFD_TUNING_JSON"] = str(tuning_cand)

    multi_rank = slug != "deepseek-v41-flash" and requested_gpus == 2
    rank0_env_extra: dict[str, str] = {}
    rank1_env_extra: dict[str, str] = {}
    rank1_argv: list[str] | None = None

    if slug == "deepseek-v41-flash":
        env_vars.update({
            "AFD_PEER_HOST": worker_host,
            "AFD_PEER_PORT": str(worker_port),
            "AFD_LOCAL_LAYERS": str(local_layers),
            "AFD_TP_SIZE": str(requested_gpus),
            "AFD_LINK_TOPOLOGY": engine_topology,
            "AFD_DSPARK_BLOCK": str(dspark_block if dspark_block is not None else 7),
            "AFD_DSPARK_POLICY": dspark_policy or "adaptive",
            "AFD_ENGRAM_OFFLOAD": engram_offload or "auto",
            "AFD_STATS_PORT": str(stats_port if stats_port is not None else default_stats_port(port)),
            "AFD_STATS_BIND_LAN": "1" if (not _is_loopback(host) and bool(api_key)) else "0",
        })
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
        if rank1_local_layers is not None and rank1_local_layers > local_layers:
            env_vars["TF_AFD_RANK1_LOCAL_LAYERS"] = str(rank1_local_layers)
        if slug == "nemotron-3-super-120b-nvfp4":
            env_vars["TF_AFD_NO_MTP"] = "1"
        if slug == "minimax-m3-nvfp4":
            env_vars["TF_MINIMAX_HOST_SNAPS"] = os.environ.get("TF_MINIMAX_HOST_SNAPS", "1")
        if multi_rank:
            nccl_id = _pick_nccl_comm_id(dry_run)
            dev0, dev1 = _resolve_tp2_devices()
            rank_prefix = "TF_MINIMAX" if slug == "minimax-m3-nvfp4" else "TF_NEMOTRON"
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
            if context_val is not None:
                rank1_argv.extend(["--context", str(int(context_val))])
            if parallel_val is not None:
                rank1_argv.extend(["--parallel", str(int(parallel_val))])

    def _redact_env(d: dict[str, str]) -> dict[str, str]:
        return {k: ("<redacted>" if ("TOKEN" in k or "API_KEY" in k) else v) for k, v in d.items()}

    payload: dict[str, Any] = {
        "ok": True,
        "mode": "dry_run" if dry_run else "running",
        "model": slug,
        "gpus": requested_gpus,
        "multi_rank": multi_rank,
        "local_layers": local_layers,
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
        "dspark_block": dspark_block if dspark_block is not None else (7 if slug == "deepseek-v41-flash" else None),
        "dspark_policy": dspark_policy if dspark_policy is not None else ("adaptive" if slug == "deepseek-v41-flash" else None),
        "engram_offload": engram_offload or ("auto" if slug == "deepseek-v41-flash" else None),
        "wire_format": "bf16 (lossless)",
        "auth": "api_key (env: HYBRIDAFD_API_KEY)" if api_key else ("loopback" if _is_loopback(host) else "none (unsafe)"),
        "worker_probe": worker_probe,
        "worker_peer1_probe": worker_peer1_probe,
        "checks": checks,
        "warnings": warnings,
        "env": _redact_env(env_vars),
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
    if payload.get("model") == "deepseek-v41-flash":
        sp = payload.get("stats_port") or default_stats_port(DEFAULT_API_PORT)
        env_p = payload.get("env") if isinstance(payload.get("env"), dict) else {}
        s_host = "0.0.0.0" if env_p.get("AFD_STATS_BIND_LAN") == "1" else "127.0.0.1"
        lines.append(
            f"  Stats  : http://{s_host}:{sp}/afd_stats (DeepSeek telemetry sidecar; `./hybridafd monitor --model deepseek-v41-flash`)"
        )
    for c in payload.get("checks", []):
        lines.append(f"  [{c['status']:4s}] {c['check']}: {c['detail']}")
    return "\n".join(lines)
