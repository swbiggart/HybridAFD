# SPDX-License-Identifier: Apache-2.0
"""First-class `./hybridafd tune` CLI subcommand handler and human formatter.

Supports local Metal 4 / CUDA Blackwell kernel autotuning and `--worker` cluster tune
(fabric probe, link gut-check, placement solve, `--live-verify`, `--live-verify-full`).
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from cli.afd_adapter import (
    AFD_OP_BENCH_PROBE,
    AfdFabricTransport,
    AfdTopologyAdapter,
    _recv_afd_frame,
    _send_afd_frame,
    catalog_to_layer_graph,
    rebuild_plan_for_candidate,
    run_live_verify_full,
    schema_bridge,
)
from cli.catalog import Catalog, REPO_ROOT
from cli.errors import HybridAFDError
try:
    from cli.fabric_audit import format_fabric_audit_human, run_fabric_audit
except ImportError:  # v0.1.0 export without fabric_audit
    def run_fabric_audit(*_args: Any, **_kwargs: Any) -> dict[str, Any]:  # type: ignore[misc]
        raise HybridAFDError("ERR_INVALID_ARGS", "`--check-fabric` requires HybridAFD v0.2.1+ (`cli/fabric_audit.py`).")

    def format_fabric_audit_human(_payload: Any) -> str:  # type: ignore[misc]
        return ""
try:
    from cli.horizon_tui import open_tune_horizon, validate_view
except ImportError:  # v0.1.0 export without horizon_tui
    def open_tune_horizon(*, on_event: Any = None, **kwargs: Any):  # type: ignore[misc]
        return contextlib.nullcontext(on_event)

    _VIEW_MODES_FALLBACK = ("layers", "spectrum", "quiet", "delta")

    def validate_view(raw: str | None, *, default: str = "spectrum") -> str:
        if raw is None or not str(raw).strip():
            return default
        v = str(raw).strip().lower()
        if v not in _VIEW_MODES_FALLBACK:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--view must be one of {_VIEW_MODES_FALLBACK} (got {raw!r}).",
                fix=f"Pass one of: {', '.join(_VIEW_MODES_FALLBACK)}.",
            )
        return v
from cli.ports import DEFAULT_WORKER_PORT
from cli.serve_cmd import parse_worker_addr, probe_gpu_local
from cli.worker_cmd import probe_mac_local
from tools.tune_runner import (
    DEFAULT_BATCHES,
    DEFAULT_HYSTERESIS_PCT,
    DEFAULT_INTERLEAVED_ROUNDS,
    QUANT_FAMILIES,
    run_tune,
)

_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if _FABRICTUNE_SRC.is_dir() and str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from fabrictune.gut_check import check_link_health, check_silicon_health  # noqa: E402
from fabrictune.hw_probe import (  # noqa: E402
    canonical_sku_id,
    load_hardware_receipt,
    probe_cuda_silicon,
    probe_metal_silicon,
)
from fabrictune.solver import solve_placement  # noqa: E402


def _infer_link_class(local_nic: dict[str, Any], peer_nic: dict[str, Any], bw_bidir_gb_s: float) -> str:
    is_tb5_pcie = any(
        bool(nic.get("is_tb5_pcie"))
        or str(nic.get("driver") or "") == "AppleEthernetMLX5"
        or int(nic.get("mtu") or 0) == 2034
        for nic in (local_nic, peer_nic)
        if isinstance(nic, dict)
    )
    speeds = [
        float(s)
        for s in (local_nic.get("link_gbps"), peer_nic.get("link_gbps"))
        if isinstance(s, (int, float)) and float(s) > 0.0
    ]
    if speeds:
        g = min(speeds)
        if g >= 200.0:
            return "400g_roce"
        if g >= 90.0:
            return "tb5_pcie_100gbe" if is_tb5_pcie else "100gbe"
        if g >= 60.0:
            return "80g_tb5"
        if g >= 30.0:
            return "40g_usb4"
        if g >= 20.0:
            return "tb5_pcie_100gbe" if is_tb5_pcie else "25gbe"
        if g >= 8.0:
            return "10gbe"
        if g >= 2.0:
            return "2.5gbe"
        return "1gbe"
    if bw_bidir_gb_s >= 7.0:
        return "100gbe"
    if bw_bidir_gb_s >= 3.0:
        return "80g_tb5"
    if bw_bidir_gb_s >= 2.0:
        return "tb5_pcie_100gbe" if is_tb5_pcie else "25gbe"
    if bw_bidir_gb_s >= 0.7:
        return "10gbe"
    if bw_bidir_gb_s >= 0.2:
        return "2.5gbe"
    return "1gbe"


def _probe_local_silicon_safe(
    *,
    strict: bool = False,
    export_path: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """Run local Silicon Probe + Gut-Check, falling back gracefully if compiler/prober is absent."""
    sys_os = platform.system()
    receipt: dict[str, Any] | None = None
    host_metrics: dict[str, Any] = {}
    gut_check: dict[str, Any] | None = None

    try:
        if sys_os == "Darwin":
            receipt = probe_metal_silicon()
            mac_info = probe_mac_local()
            host_metrics = {
                "vram_or_ram_gib": float(mac_info.get("ram_gib") or 96.0),
                "host_ram_usable_gib": float(mac_info.get("ram_gib") or 96.0),
                "gpu_count": 1,
            }
        elif sys_os == "Linux":
            receipt, host_metrics = probe_cuda_silicon(skip_nvme=False)
            host_metrics.setdefault("vram_or_ram_gib", float(host_metrics.get("total_vram_gib") or 32.0))
    except Exception as exc:
        if export_path:
            raise HybridAFDError(
                "ERR_BINARY_MISSING",
                f"Local Silicon Probe failed while exporting hardware receipt: {exc}",
                fix="Ensure `clang++` (macOS) or `nvcc` + NVIDIA driver (Linux) is available.",
            ) from exc
        receipt = None

    if receipt is not None:
        gut_check = check_silicon_health(receipt, strict=strict)
        if export_path:
            out_p = Path(export_path).expanduser()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            bridged = schema_bridge(receipt, direction="to_hybridafd")
            out_p.write_text(json.dumps(bridged, indent=2) + "\n", encoding="utf-8")
        if gut_check.get("strict_fail"):
            raise HybridAFDError(
                "ERR_STRICT_WARNING",
                f"Silicon Gut-Check failed under --strict: {gut_check.get('summary')}",
                details={"silicon_gut_check": gut_check},
            )
    return receipt, gut_check, host_metrics


def _run_phase1_live_verify(
    transport: AfdFabricTransport,
    host: str,
    port: int,
    graph: dict[str, Any],
    *,
    timeout_s: float = 10.0,
    on_event: Any = None,
) -> dict[str, Any]:
    """<= 10s Phase-1 live interleaved wire probe at exact model `B_eff` activation frame sizes."""
    t_start = time.perf_counter()
    hidden = int(graph.get("moe_hidden_size") or graph.get("hidden_size") or 4096)
    topk = int(graph.get("num_experts_per_tok") or 6)
    sock, _meta = transport._connect_and_hello(host, port, min(timeout_s, 8.0))
    measurements: dict[str, dict[str, float]] = {}
    req_id = 500
    try:
        for b_eff in (1, 4):
            if time.perf_counter() - t_start > timeout_s - 1.0:
                break
            tx_b = max(64, int(b_eff * (2 * hidden + 8 * topk)))
            rx_b = max(64, int(b_eff * (2 * hidden)))
            payload = b"\x5a" * tx_b
            samples_us: list[float] = []
            for it in range(2 + 12):
                req_id += 1
                meta_b = struct.pack("<IIII", 3, tx_b, rx_b, 0)
                t0 = time.perf_counter()
                _send_afd_frame(sock, AFD_OP_BENCH_PROBE, req_id, meta_b + payload)
                op, _, resp = _recv_afd_frame(sock)
                dt_us = (time.perf_counter() - t0) * 1e6
                if op != AFD_OP_BENCH_PROBE or len(resp) < 16:
                    raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Invalid live-verify BENCH_PROBE reply op={op}")
                status, _, _ = struct.unpack("<IIQ", resp[:16])
                if status != 0:
                    raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Worker returned live-verify status={status}")
                if it >= 2:
                    samples_us.append(dt_us)
            samples_us.sort()
            p50 = samples_us[len(samples_us) // 2] if samples_us else 0.0
            measurements[f"B={b_eff}"] = {
                "tx_bytes": float(tx_b),
                "rx_bytes": float(rx_b),
                "wire_p50_us": round(p50, 2),
                "wire_min_us": round(samples_us[0], 2) if samples_us else 0.0,
            }
            if on_event is not None:
                on_event({
                    "event": "l3_bringup",
                    "checks": [(k, True) for k in measurements],
                })
    finally:
        sock.close()
    return {
        "ok": True,
        "wall_s": round(time.perf_counter() - t_start, 3),
        "measurements": measurements,
    }


def _parse_verify_k(raw: Any) -> list[int] | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    out: list[int] = []
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            out.append(int(tok))
        except ValueError as exc:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --verify-k entry {tok!r}: expected comma-separated integers.") from exc
    return out or None


def _run_cluster_tune(
    args: Any,
    *,
    cwd: Path | None = None,
    transport_factory: Any = AfdFabricTransport,
    step_probe_fn: Any = None,
    on_event: Any = None,
) -> dict[str, Any]:
    """Execute cluster tune (`./hybridafd tune --worker <mac-ip:port>`)."""
    worker_raw = str(getattr(args, "worker", "") or "").strip()
    worker_host, worker_port = parse_worker_addr(worker_raw, DEFAULT_WORKER_PORT)
    token = getattr(args, "token", None) or os.environ.get("HYBRIDAFD_TOKEN") or ""
    strict = bool(getattr(args, "strict", False))
    require_wired = bool(getattr(args, "require_wired", False))
    goal = str(getattr(args, "goal", "balanced") or "balanced").strip().lower()
    export_hw = getattr(args, "export_hw_receipt", None)
    lock_out_raw = getattr(args, "lock_out", None) or "hybridafd.lock.json"
    lock_out_path = Path(lock_out_raw).expanduser()
    if cwd is not None and not lock_out_path.is_absolute():
        lock_out_path = Path(cwd) / lock_out_path

    cat = Catalog.load()
    model_arg = str(getattr(args, "model", None) or "auto").strip()
    target_models = (
        [cat.get_model(model_arg)]
        if model_arg != "auto"
        else list(cat.public_models(include_lab=False))
    )
    first_graph = catalog_to_layer_graph(target_models[0])

    # 1. Local Silicon Probe + Gut-Check
    local_receipt, local_silicon_gc, host_metrics = _probe_local_silicon_safe(
        strict=strict,
        export_path=export_hw,
    )

    # 2. Remote Mac Worker Info, Tuning Digest, and Fabric Probe
    transport = transport_factory(token=token)
    remote = transport.fetch_worker_info_and_digest(
        worker_host,
        worker_port,
        quant=str(target_models[0].get("quant_family", "")),
        shape=str(first_graph.get("shape_slug", "")),
    )
    link_probe = transport.probe_link(worker_host, worker_port)

    winfo = remote.get("worker_info") or {}
    tdigest = remote.get("tuning_digest") or {}
    local_nic = link_probe.get("nic") if isinstance(link_probe.get("nic"), dict) else {}
    peer_nic = winfo.get("nic") if isinstance(winfo.get("nic"), dict) else {}
    bw_bidir = float(link_probe.get("bw_bidir_GB_s") or 0.0)
    link_class = _infer_link_class(local_nic, peer_nic, bw_bidir)

    link_gc = check_link_health(
        link_probe,
        link_class,
        peer_nic=peer_nic,
        strict=strict,
        require_wired=require_wired,
    )
    if link_gc.get("suboptimal_fabric"):
        raise HybridAFDError(
            "ERR_SUBOPTIMAL_FABRIC",
            f"Fabric check failed: {'; '.join(link_gc.get('diagnostics') or ['suboptimal link'])}",
            fix="Bind coordinator and Mac worker to wired Ethernet/Thunderbolt (>= 100 Mb/s, non-Wi-Fi).",
            details={"link_gut_check": link_gc, "link_probe": link_probe},
        )
    if link_gc.get("strict_fail"):
        raise HybridAFDError(
            "ERR_STRICT_WARNING",
            f"Link Gut-Check failed under --strict: {'; '.join(link_gc.get('diagnostics') or ['degraded link'])}",
            details={"link_gut_check": link_gc, "link_probe": link_probe},
        )

    # 3. Assemble live ClusterGraph & FabricGraph
    if local_receipt is not None and local_receipt.get("vendor") == "nvidia":
        gpu_count = max(1, int(host_metrics.get("gpu_count") or 1))
        total_vram = float(host_metrics.get("total_vram_gib") or host_metrics.get("vram_or_ram_gib") or 32.0)
        vram_per_gpu = total_vram / float(gpu_count)
        g_ceil = dict(local_receipt["ceilings"])
        g_sku = str(local_receipt["sku_id"])
        host_ram_usable = float(host_metrics.get("host_ram_usable_gib") or 64.0)
        gpu_nodes = [
            {
                "id": f"gpu{i}",
                "role": "coordinator",
                "sku_id": g_sku,
                "ceilings": g_ceil,
                "host": {
                    "vram_or_ram_gib": vram_per_gpu,
                    "host_ram_usable_gib": host_ram_usable,
                    "nvme_rand4k_p50_us": host_metrics.get("nvme_rand4k_p50_us"),
                    "p2p_unidir_GB_s": host_metrics.get("p2p_unidir_GB_s"),
                },
            }
            for i in range(gpu_count)
        ]
    else:
        # Fallback when invoked from macOS or without native CUDA prober
        gpu_probe = probe_gpu_local()
        gpu_count = max(1, int(gpu_probe.get("gpus") or 1))
        total_vram = float(gpu_probe.get("total_vram_gib") or 96.0)
        vram_per_gpu = total_vram / float(gpu_count)
        g_arch = gpu_probe.get("arch") or "sm_120"
        rec_fb = load_hardware_receipt("nvidia_dgx_spark_gb10" if g_arch == "sm_121" else "nvidia_rtx_pro_6000_maxq")
        g_ceil = dict(rec_fb["ceilings"]) if rec_fb else {"dram_floor_GB_s": 1580.0, "fp16_tflops": 430.0}
        g_sku = str(rec_fb["sku_id"]) if rec_fb else "nvidia_rtx_pro_6000_maxq"
        gpu_nodes = [
            {
                "id": f"gpu{i}",
                "role": "coordinator",
                "sku_id": g_sku,
                "ceilings": g_ceil,
                "host": {"vram_or_ram_gib": vram_per_gpu, "host_ram_usable_gib": 64.0},
            }
            for i in range(gpu_count)
        ]

    mac_ram = float(winfo.get("ram_gib") or winfo.get("total_ram_gib") or 96.0)
    mac_chip = str(winfo.get("chip") or winfo.get("chip_name") or "Apple M5 Ultra")
    mac_cores = int(winfo.get("gpu_cores") or 80)
    mac_sku = canonical_sku_id("apple", mac_chip, mac_cores)
    mac_rec = load_hardware_receipt(mac_sku)
    m_ceil = dict(mac_rec["ceilings"]) if mac_rec else {
        "dram_floor_GB_s": float(tdigest.get("dram_floor_GB_s") or 580.0),
        "fp16_tflops": 28.0,
    }
    mac_node: dict[str, Any] = {
        "id": "mac0",
        "role": "worker",
        "sku_id": mac_sku,
        "ceilings": m_ceil,
        "host": {
            "vram_or_ram_gib": mac_ram,
            "wired_limit_mb": winfo.get("wired_limit_mb"),
            "swap_used_mb": winfo.get("swap_used_mb"),
        },
    }
    if isinstance(tdigest, dict) and tdigest.get("tuned"):
        mac_node["tuning_digest"] = tdigest

    cluster = {"nodes": gpu_nodes + [mac_node]}
    fabric = [
        {
            "src": "gpu0",
            "dst": "mac0",
            "link_class": link_class,
            "rtt_p50_us": float(link_probe.get("rtt_p50_us") or 180.0),
            "bw_bidir_GB_s": max(0.05, bw_bidir),
            "mtu": int(local_nic.get("mtu") or 1500),
        }
    ]
    tuning_digests = {"mac0": tdigest} if (isinstance(tdigest, dict) and tdigest.get("entries")) else None

    # 4. Solve placement via FabricTune + AfdTopologyAdapter
    adapter = AfdTopologyAdapter()
    chosen_model: dict[str, Any] | None = None
    chosen_plan: dict[str, Any] | None = None
    chosen_graph: dict[str, Any] | None = None
    last_err = "no model fit hardware"
    for m in target_models:
        g = catalog_to_layer_graph(m)
        try:
            pl = solve_placement(
                cluster,
                fabric,
                g,
                adapter,
                goal=goal,
                tuning_digests=tuning_digests,
            )
            if chosen_plan is None or float(pl["composite_score"]) > float(chosen_plan["composite_score"]):
                chosen_model = m
                chosen_plan = pl
                chosen_graph = g
        except ValueError as exc:
            last_err = str(exc)
            continue

    if chosen_plan is None or chosen_model is None or chosen_graph is None:
        raise HybridAFDError(
            "ERR_NO_FEASIBLE_CANDIDATE",
            f"No feasible placement found for model={model_arg!r} on probed cluster ({last_err}).",
        )

    chosen_plan["adapter_config"]["model_slug"] = chosen_model["slug"]
    chosen_plan["adapter_config"]["worker_addr"] = f"{worker_host}:{worker_port}"

    dry_run = bool(getattr(args, "dry_run", False))
    pred_dc1 = (chosen_plan.get("predicted_benchmark") or {}).get("decode_c1") or {}
    pred_spec = pred_dc1.get("speculative") or pred_dc1.get("base") or {}
    live_verify_res: dict[str, Any] | None = None
    live_verify_full_res: dict[str, Any] | None = None
    with open_tune_horizon(
        on_event=on_event,
        model=str(chosen_model["slug"]),
        rig_label=f"{len(gpu_nodes)}× GPU + {mac_chip}",
        view=validate_view(getattr(args, "view", None), default="spectrum"),
        theme=str(getattr(args, "theme", "auto") or "auto"),
        no_tui=bool(getattr(args, "no_tui", False)),
        want_json=bool(getattr(args, "json", False)),
        predicted_tok_s=pred_spec.get("tok_s"),
        band_pct=pred_spec.get("band_pct"),
        selected_k=int((chosen_plan.get("adapter_config") or {}).get("local_layers", 0)),
        total_layers=int(chosen_graph.get("num_hidden_layers") or chosen_model.get("layers") or 0),
        gpus=len(gpu_nodes),
        macs=1,
        gpu_cap_gib=max(1.0, float(gpu_nodes[0]["host"]["vram_or_ram_gib"])),
        mac_cap_gib=max(1.0, mac_ram),
    ) as eff_cb:
        if bool(getattr(args, "live_verify", False)) and not dry_run:
            live_verify_res = _run_phase1_live_verify(transport, worker_host, worker_port, chosen_graph, on_event=eff_cb)
            chosen_plan["adapter_config"]["live_verify"] = live_verify_res

        if bool(getattr(args, "live_verify_full", False)):
            incumbent_k = int((chosen_plan.get("adapter_config") or {}).get("local_layers", 0))
            explicit_ks = _parse_verify_k(getattr(args, "verify_k", None))
            raw_vr = getattr(args, "verify_rounds", None)
            verify_rounds = DEFAULT_INTERLEAVED_ROUNDS if raw_vr is None else int(raw_vr)
            raw_vs = getattr(args, "verify_steps", None)
            verify_steps = 16 if raw_vs is None else int(raw_vs)
            hyst_pct = float(getattr(args, "hysteresis_pct", DEFAULT_HYSTERESIS_PCT))
            live_verify_full_res = run_live_verify_full(
                adapter=adapter,
                cluster=cluster,
                fabric=fabric,
                graph=chosen_graph,
                model_slug=str(chosen_model["slug"]),
                incumbent_k=incumbent_k,
                worker_host=worker_host,
                worker_port=worker_port,
                weights_dir=getattr(args, "weights", None),
                explicit_ks=explicit_ks,
                rounds=verify_rounds,
                steps=verify_steps,
                hysteresis_pct=hyst_pct,
                goal=goal,
                tuning_digests=tuning_digests,
                verify_url=getattr(args, "verify_url", None),
                api_key=os.environ.get("HYBRIDAFD_API_KEY"),
                dry_run=dry_run,
                step_probe_fn=step_probe_fn,
                worker_info=winfo,
                on_event=eff_cb,
            )
            if not dry_run and (live_verify_full_res.get("switched") or int(live_verify_full_res.get("winner_k", incumbent_k)) != incumbent_k) and isinstance(live_verify_full_res.get("selected_candidate"), dict):
                chosen_plan = rebuild_plan_for_candidate(
                    adapter=adapter,
                    cluster=cluster,
                    fabric=fabric,
                    graph=chosen_graph,
                    candidate=live_verify_full_res["selected_candidate"],
                    base_plan=chosen_plan,
                    goal=goal,
                    tuning_digests=tuning_digests,
                )
                chosen_plan["adapter_config"]["model_slug"] = chosen_model["slug"]
                chosen_plan["adapter_config"]["worker_addr"] = f"{worker_host}:{worker_port}"
            chosen_plan["adapter_config"]["live_verify_full"] = {
                k: v for k, v in live_verify_full_res.items() if k != "selected_candidate"
            }

    bridged_lock = schema_bridge(chosen_plan, direction="to_hybridafd")
    if not dry_run:
        lock_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_lock = lock_out_path.with_suffix(lock_out_path.suffix + f".tmp.{os.getpid()}")
        tmp_lock.write_text(json.dumps(bridged_lock, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_lock, lock_out_path)

    return {
        "ok": True,
        "mode": "cluster_tune",
        "dry_run": dry_run,
        "model": chosen_model["slug"],
        "goal": goal,
        "worker": f"{worker_host}:{worker_port}",
        "lock_file": None if dry_run else str(lock_out_path),
        "silicon_gut_check": local_silicon_gc,
        "link_gut_check": link_gc,
        "link_probe": link_probe,
        "worker_info": winfo,
        "tuning_digest": tdigest,
        "live_verify": live_verify_res,
        "live_verify_full": (
            {k: v for k, v in live_verify_full_res.items() if k != "selected_candidate"}
            if isinstance(live_verify_full_res, dict)
            else None
        ),
        "placement_plan": bridged_lock,
    }


def run_tune_cmd(
    args: Any,
    *,
    cwd: Path | None = None,
    run_fn: Any = subprocess.run,
    transport_factory: Any = AfdFabricTransport,
    step_probe_fn: Any = None,
    on_event: Any = None,
) -> dict[str, Any]:
    """Execute `./hybridafd tune` (local Metal/CUDA autotuner, `--check-fabric` audit, or `--worker` cluster tune)."""
    if bool(getattr(args, "check_fabric", False)):
        audit_res = run_fabric_audit(iface=getattr(args, "iface", None), run_fn=run_fn)
        if bool(getattr(args, "strict", False)) and audit_res.get("findings"):
            first = audit_res["findings"][0]
            raise HybridAFDError(
                "ERR_STRICT_WARNING",
                f"--check-fabric --strict found {len(audit_res['findings'])} warning(s): {first.get('detail')}",
                fix="; ".join(audit_res.get("remediation_commands") or []) or "Inspect fabric audit findings.",
                details=audit_res,
            )
        return audit_res
    tui_view = validate_view(getattr(args, "view", None), default="spectrum")
    tui_theme = str(getattr(args, "theme", "auto") or "auto")
    no_tui = bool(getattr(args, "no_tui", False))
    want_json = bool(getattr(args, "json", False))
    if getattr(args, "worker", None):
        return _run_cluster_tune(
            args,
            cwd=cwd,
            transport_factory=transport_factory,
            step_probe_fn=step_probe_fn,
            on_event=on_event,
        )
    if bool(getattr(args, "live_verify_full", False)):
        raise HybridAFDError(
            "ERR_NON_INTERACTIVE_MISSING_ARG",
            "`--live-verify-full` requires `--worker <mac-ip:port>`.",
            fix="Pass `--worker <mac-ip>:29950 --model <slug> --live-verify-full` (with `--dry-run` or `--verify-url`).",
        )

    export_hw = getattr(args, "export_hw_receipt", None)
    strict = bool(getattr(args, "strict", False))
    verify_only = bool(getattr(args, "verify_only", False))
    replay_only = bool(getattr(args, "replay_only", False))
    config_path = getattr(args, "config", None)
    dims_spec = getattr(args, "dims", None)
    core_keyed = bool(getattr(args, "core_keyed", False))

    silicon_gc: dict[str, Any] | None = None
    if export_hw:
        _rec, silicon_gc, _hm = _probe_local_silicon_safe(strict=strict, export_path=export_hw)
        if not verify_only and not replay_only and getattr(args, "out", None) is None and not config_path and not dims_spec and getattr(args, "shape", "auto") == "auto":
            return {
                "ok": True,
                "mode": "export_hw_receipt",
                "hardware_receipt_path": str(Path(export_hw).expanduser()),
                "silicon_gut_check": silicon_gc,
            }

    quant = str(getattr(args, "quant", "all") or "all")
    shape_raw = str(getattr(args, "shape", "auto") or "auto").strip()
    shapes = None if (not shape_raw or shape_raw == "auto") else [s.strip() for s in shape_raw.split(",") if s.strip()]

    batches_raw = str(getattr(args, "batches", "") or "").strip()
    try:
        batches = (
            [int(x.strip()) for x in batches_raw.split(",") if x.strip()]
            if batches_raw
            else list(DEFAULT_BATCHES)
        )
    except ValueError as exc:
        raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --batches value {batches_raw!r}: {exc}") from exc

    # Linux CUDA autotuner dispatch when running live on Linux
    if platform.system() == "Linux" and run_fn is subprocess.run and not replay_only:
        from tools.cuda_tune_runner import run_cuda_tune

        if silicon_gc is None and not verify_only:
            _, silicon_gc, _ = _probe_local_silicon_safe(strict=strict)
        out_raw = getattr(args, "out", None)
        sweep_log_raw = getattr(args, "sweep_log", None)
        tuning_dir = (Path(cwd) / "tuning") if cwd is not None else (REPO_ROOT / "tuning")
        with open_tune_horizon(
            on_event=on_event, model="cuda-kernels", rig_label="NVIDIA Blackwell", domain="C",
            view=tui_view, theme=tui_theme, no_tui=no_tui, want_json=want_json,
            hysteresis_pct=float(getattr(args, "hysteresis_pct", DEFAULT_HYSTERESIS_PCT)),
            total_rounds=int(getattr(args, "rounds", DEFAULT_INTERLEAVED_ROUNDS)), gpus=1, macs=0,
        ) as eff_cuda_cb:
            cuda_res = run_cuda_tune(
                out_path=Path(out_raw) if out_raw else None,
                sweep_log_path=Path(sweep_log_raw).expanduser() if sweep_log_raw else None,
                tuning_dir=tuning_dir,
                config_path=config_path,
                dims_spec=dims_spec,
                warmup=int(getattr(args, "warmup", 5)),
                iters=int(getattr(args, "iters", 25)),
                interleaved_rounds=int(getattr(args, "rounds", DEFAULT_INTERLEAVED_ROUNDS)),
                hysteresis_pct=float(getattr(args, "hysteresis_pct", DEFAULT_HYSTERESIS_PCT)),
                deterministic=bool(getattr(args, "deterministic", True)),
                stability_runs=int(getattr(args, "stability_runs", 1)),
                strict_stability=bool(getattr(args, "strict_stability", False)),
                verify_only=verify_only,
                rebuild=bool(getattr(args, "rebuild", False)),
                run_fn=run_fn,
                on_event=eff_cuda_cb,
            )
        if silicon_gc is not None:
            cuda_res["silicon_gut_check"] = silicon_gc
        return cuda_res

    out_raw = getattr(args, "out", None)
    out_path = Path(out_raw) if out_raw else None
    sweep_log_raw = getattr(args, "sweep_log", None)
    sweep_log_path = Path(sweep_log_raw).expanduser() if sweep_log_raw else None
    tuning_dir = (Path(cwd) / "tuning") if cwd is not None else None

    kwargs: dict[str, Any] = {
        "quant": quant,
        "shapes": shapes,
        "config_path": config_path,
        "dims_spec": dims_spec,
        "batches": batches,
        "out_path": out_path,
        "sweep_log_path": sweep_log_path,
        "core_keyed": core_keyed,
        "verify_only": verify_only,
        "replay_only": replay_only,
        "skip_replay": bool(getattr(args, "skip_replay", False)),
        "warmup": int(getattr(args, "warmup", 3)),
        "iters": int(getattr(args, "iters", 11)),
        "rebuild": bool(getattr(args, "rebuild", False)),
        "deterministic": bool(getattr(args, "deterministic", True)),
        "guided": bool(getattr(args, "guided", False)),
        "stability_runs": int(getattr(args, "stability_runs", 1)),
        "strict_stability": bool(getattr(args, "strict_stability", False)),
        "align_offset": int(getattr(args, "align_offset", 0)),
        "interleaved_rounds": int(getattr(args, "rounds", DEFAULT_INTERLEAVED_ROUNDS)),
        "hysteresis_pct": float(getattr(args, "hysteresis_pct", DEFAULT_HYSTERESIS_PCT)),
        "run_fn": run_fn,
    }
    if tuning_dir is not None:
        kwargs["tuning_dir"] = tuning_dir

    with open_tune_horizon(
        on_event=on_event, model=f"metal-{quant}", rig_label="Apple Silicon Metal 4", domain="M",
        view=tui_view, theme=tui_theme, no_tui=no_tui, want_json=want_json,
        hysteresis_pct=float(getattr(args, "hysteresis_pct", DEFAULT_HYSTERESIS_PCT)),
        total_rounds=int(getattr(args, "rounds", DEFAULT_INTERLEAVED_ROUNDS)), gpus=0, macs=1,
    ) as eff_metal_cb:
        if eff_metal_cb is not None:
            kwargs["on_event"] = eff_metal_cb
        try:
            res = run_tune(**kwargs)
            if silicon_gc is not None:
                res["silicon_gut_check"] = silicon_gc
            return res
        except HybridAFDError:
            raise
        except FileNotFoundError as exc:
            raise HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                str(exc),
                fix="Verify tuning table / Metal shader paths or pass `--quant mxfp4`.",
            ) from exc
        except ValueError as exc:
            raise HybridAFDError("ERR_INVALID_ARGS", str(exc)) from exc
        except RuntimeError as exc:
            msg = str(exc)
            code = "ERR_BINARY_MISSING" if ("Failed to compile" in msg or "clang++" in msg) else "ERR_INVALID_ARGS"
            raise HybridAFDError(code, msg) from exc


def format_tune_human(payload: dict[str, Any]) -> str:
    """Format `./hybridafd tune` results for human operators."""
    if payload.get("mode") == "fabric_audit":
        return format_fabric_audit_human(payload)

    if payload.get("mode") == "cluster_tune":
        pl = payload.get("placement_plan") or {}
        ac = pl.get("adapter_config") or {}
        lgc = payload.get("link_gut_check") or {}
        pred = pl.get("predicted_benchmark") or {}
        dc1 = pred.get("decode_c1") or {}
        spec = dc1.get("speculative") or dc1.get("base") or {}
        lines = [
            f"HybridAFD Cluster Tune — {payload.get('model')} (goal={payload.get('goal')})",
            f"  Worker   : {payload.get('worker')} | Link: {lgc.get('status', 'OK')} ({lgc.get('link_class')}, RTT p50={lgc.get('rtt_p50_us')} us)",
            f"  Split    : K={ac.get('local_layers')} (TP={ac.get('tp')}, EP={ac.get('ep')}, offload={ac.get('offload_mode')})",
            f"  Predicted: C=1 ~{spec.get('tok_s', 0.0):.1f} tok/s (±{spec.get('band_pct', 12):.0f}%, tier={pred.get('calibration_tier')})",
            f"  Lockfile : {payload.get('lock_file')}",
        ]
        lv = payload.get("live_verify")
        if isinstance(lv, dict):
            lines.append(f"  Verify   : Phase-1 live wire verify PASS ({lv.get('wall_s')}s)")
        lvf = payload.get("live_verify_full")
        if isinstance(lvf, dict):
            if lvf.get("dry_run"):
                lines.append(
                    f"  VerifyP2 : Phase-2 live-verify-full DRY-RUN (draft=OFF, K={lvf.get('candidate_ks')}, "
                    f"rounds={lvf.get('rounds')}, gate>={lvf.get('min_paired_wins')}/{lvf.get('rounds')})"
                )
            else:
                st = (lvf.get("tournament") or {}).get("stats") or {}
                lines.append(
                    f"  VerifyP2 : Phase-2 live-verify-full PASS (draft=OFF, winner K={lvf.get('winner_k')} "
                    f"vs incumbent K={lvf.get('incumbent_k')}, wins={st.get('paired_wins')}/{st.get('paired_rounds')}, "
                    f"reason={st.get('tie_break_reason')})"
                )
        return "\n".join(lines)

    if payload.get("mode") == "export_hw_receipt":
        sgc = payload.get("silicon_gut_check") or {}
        return "\n".join([
            f"HybridAFD Hardware Receipt Export — {sgc.get('sku_id', 'local')}",
            f"  Gut-Check: {sgc.get('status', 'OK')} — {sgc.get('summary', '')}",
            f"  Written  : {payload.get('hardware_receipt_path')}",
        ])

    lines = [
        f"HybridAFD Autotuning — {payload.get('chip', payload.get('arch', 'Apple Silicon'))} ({payload.get('chip_slug', '')})",
        f"  Status : {'PASS' if payload.get('ok') else 'FAIL'}",
    ]
    results = payload.get("results") or {}
    for qname in results:
        res = results[qname]
        status = "OK" if res.get("ok") else "FAIL"
        parts = [f"  [{qname:7s}] {status} ({res.get('mode', 'tune')})"]
        if "memcpy_floor_gbps" in res:
            parts.append(f"DRAM floor {res['memcpy_floor_gbps']:.1f} GB/s")
        if "entries" in res:
            parts.append(f"{res['entries']} entries")
        if int(res.get("stability_runs", 1)) > 1:
            parts.append(
                f"stability={'PASS' if res.get('stability_verified') else 'FAIL'} "
                f"({res['stability_runs']}x)"
            )
        if "tuning_file" in res:
            parts.append(f"-> {res['tuning_file']}")
        rep = res.get("replay")
        if isinstance(rep, dict):
            parts.append(
                f"replay {rep.get('winning_pso_wall_ms', 0.0):.2f} ms "
                f"({rep.get('unique_winning_pipelines', 0)} PSOs, parity={rep.get('all_parity_ok')})"
            )
        lines.append(" | ".join(parts))
    return "\n".join(lines)


__all__ = ["QUANT_FAMILIES", "format_tune_human", "run_tune_cmd"]
