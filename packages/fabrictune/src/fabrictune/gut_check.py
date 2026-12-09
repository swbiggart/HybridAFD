# SPDX-License-Identifier: Apache-2.0
"""Layer 1 pure silicon & link-class health engine (Silicon Gut-Check)."""
from __future__ import annotations

from typing import Any, Mapping, Optional

from .hw_probe import load_hardware_receipt, load_link_baselines

SILICON_MIN_RATIO = 0.85
LINK_BW_MIN_RATIO = 0.80
LINK_RTT_MAX_MULT = 2.0
SWITCHED_10GBE_RTT_FLOOR_US = 600.0
HARD_FLOOR_BW_GB_S = 0.0125  # 100 Mb/s
HARD_FLOOR_RTT_US = 20000.0  # 20 ms
MACOS_MLX5_MAX_MTU = 2034  # macOS DriverKit-AppleEthernetMLX5 hard MTU ceiling


def check_silicon_health(
    live_probe: Mapping[str, Any],
    baseline_receipt: Optional[Mapping[str, Any]] = None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Compare a live silicon probe against its verified `hardware_receipt.v1` baseline.

    Statuses:
      - `"OK"`: `live_dram >= 0.85 * baseline_dram` and `live_tflops >= 0.85 * baseline_tflops`
      - `"WARN"`: degraded > 15% below SKU floor (escalates under `strict=True`)
      - `"INFO"`: unknown SKU (never fails; emits PR export hint)
    """
    sku_id = str(live_probe.get("sku_id") or "").strip()
    if baseline_receipt is None and sku_id:
        baseline_receipt = load_hardware_receipt(sku_id)

    live_ceil = live_probe.get("ceilings") or {}
    live_prov = live_probe.get("provenance") or {}
    live_dram = float(live_ceil.get("dram_floor_GB_s") or 0.0)
    live_fp16 = float(live_ceil.get("fp16_tflops") or 0.0)

    if baseline_receipt is None:
        return {
            "status": "INFO",
            "ok": True,
            "strict_fail": False,
            "sku_id": sku_id or "unknown",
            "dram_ratio": None,
            "tflops_ratio": None,
            "diagnostics": [
                f"Unknown SKU {sku_id or 'unknown'!r}; proceeding using live-measured silicon ceilings."
            ],
            "export_hint": f"fabrictune probe --export {sku_id or '<sku_id>'}.json",
        }

    base_ceil = baseline_receipt.get("ceilings") or {}
    base_dram = float(base_ceil.get("dram_floor_GB_s") or 0.0)
    base_fp16 = float(base_ceil.get("fp16_tflops") or 0.0)

    dram_ratio = (live_dram / base_dram) if base_dram > 0 else 1.0
    tflops_ratio = (live_fp16 / base_fp16) if base_fp16 > 0 else 1.0

    degraded = False
    reasons: list[str] = []
    if base_dram > 0 and dram_ratio < SILICON_MIN_RATIO:
        degraded = True
        reasons.append(
            f"DRAM bandwidth {live_dram:.1f} GB/s is {dram_ratio * 100.0:.1f}% of verified "
            f"{baseline_receipt.get('sku_id')} floor ({base_dram:.1f} GB/s; threshold >= 85%)."
        )
    if base_fp16 > 0 and tflops_ratio < SILICON_MIN_RATIO:
        degraded = True
        reasons.append(
            f"FP16 compute {live_fp16:.1f} TFLOPS is {tflops_ratio * 100.0:.1f}% of verified "
            f"{baseline_receipt.get('sku_id')} floor ({base_fp16:.1f} TFLOPS; threshold >= 85%)."
        )

    # Check additional compute precisions if present on both live and baseline
    for key in ("bf16_tflops", "fp8_tflops", "fp4_tflops", "int8_tflops"):
        bval = base_ceil.get(key)
        lval = live_ceil.get(key)
        if isinstance(bval, (int, float)) and bval > 0 and isinstance(lval, (int, float)) and lval > 0:
            ratio = float(lval) / float(bval)
            if ratio < SILICON_MIN_RATIO:
                degraded = True
                reasons.append(
                    f"{key} {float(lval):.1f} is {ratio * 100.0:.1f}% of verified floor ({float(bval):.1f})."
                )

    diagnostics: list[str] = []
    vendor = str(live_probe.get("vendor") or baseline_receipt.get("vendor") or "").lower()
    if degraded:
        diagnostics.extend(reasons)
        if vendor == "apple":
            if live_prov.get("low_power_mode") is True:
                diagnostics.append("Root cause: macOS Low Power Mode is enabled (`pmset -g`). Disable Low Power Mode.")
            wl = live_prov.get("iogpu_wired_limit_mb")
            if isinstance(wl, int) and wl != 0:
                diagnostics.append(f"Root cause: iogpu.wired_limit_mb={wl} (expected 0).")
            swap_mb = live_probe.get("swap_used_mb")
            if isinstance(swap_mb, (int, float)) and float(swap_mb) > 0:
                diagnostics.append(f"Root cause: active macOS swap detected ({float(swap_mb):.1f} MB).")
            if not any("Root cause:" in d for d in diagnostics):
                diagnostics.append(
                    "Check macOS Low Power Mode (`pmset -g`), thermal throttling, swap usage, or concurrent GPU workloads."
                )
        elif vendor == "nvidia":
            pl = live_prov.get("power_limit_w")
            tdp = live_prov.get("default_tdp_w")
            if isinstance(pl, (int, float)) and isinstance(tdp, (int, float)) and float(pl) < float(tdp) * 0.95:
                diagnostics.append(f"Root cause: GPU power limit ({pl:.0f} W) is below default TDP ({tdp:.0f} W).")
            if live_prov.get("ecc_enabled") is True and baseline_receipt.get("provenance", {}).get("ecc_enabled") is False:
                diagnostics.append("Root cause: ECC memory is enabled (reduces effective DRAM bandwidth vs non-ECC baseline).")
            throttle = live_probe.get("clocks_throttle_reasons")
            if throttle:
                diagnostics.append(f"Root cause: active GPU clock throttle reasons: {throttle}.")
            if not any("Root cause:" in d for d in diagnostics):
                diagnostics.append(
                    "Check `nvidia-smi` power.limit, clocks_throttle_reasons, ECC mode, or background GPU processes."
                )

    status = "WARN" if degraded else "OK"
    strict_fail = bool(strict and degraded)
    summary = (
        f"OK ({dram_ratio * 100.0:.1f}% of verified {baseline_receipt.get('sku_id')} floor)"
        if not degraded
        else f"WARN ({dram_ratio * 100.0:.1f}% DRAM / {tflops_ratio * 100.0:.1f}% compute of {baseline_receipt.get('sku_id')} floor)"
    )
    return {
        "status": status,
        "ok": not strict_fail,
        "strict_fail": strict_fail,
        "sku_id": str(baseline_receipt.get("sku_id") or sku_id),
        "dram_ratio": round(dram_ratio, 4),
        "tflops_ratio": round(tflops_ratio, 4),
        "summary": summary,
        "diagnostics": diagnostics,
    }


def check_link_health(
    link_probe: Mapping[str, Any],
    link_class: str,
    baselines: Optional[Mapping[str, Any]] = None,
    *,
    peer_nic: Optional[Mapping[str, Any]] = None,
    strict: bool = False,
    require_wired: bool = False,
) -> dict[str, Any]:
    """Compare a live fabric probe against `fabrictune.link_baseline.v1` physical link classes.

    Auto-catches:
      - Wi-Fi misbind (local/peer wireless interface OR `rtt_p50_us > 1200` + `jitter_iqr_us > 300`)
      - 1000 Mb/s cable fallback (`bw_bidir_GB_s < 0.11` on `2.5gbe`/`10gbe` port)
      - Asymmetric MTU (e.g., `9000` vs `1500`)
      - Hard floor degradation (`< 100 Mb/s` or `rtt_p50_us > 20,000 us`)
    """
    bl = baselines if baselines is not None else load_link_baselines()
    classes = bl.get("classes") or {}
    cls_spec = classes.get(link_class)
    if cls_spec is None:
        return {
            "status": "INFO",
            "ok": True,
            "strict_fail": False,
            "suboptimal_fabric": False,
            "link_class": link_class,
            "diagnostics": [f"Unknown link class {link_class!r}; using live-measured RTT/BW."],
        }

    rtt_raw = link_probe.get("rtt_p50_us")
    rtt_p50: Optional[float] = None if rtt_raw is None else float(rtt_raw)
    jitter_iqr = float(link_probe.get("jitter_iqr_us") or 0.0)
    bw_raw = link_probe.get("bw_bidir_GB_s")
    bw_bidir: Optional[float] = None if bw_raw is None else float(bw_raw)
    backend = str(link_probe.get("probe_backend") or "native_c")
    local_nic = link_probe.get("nic") if isinstance(link_probe.get("nic"), Mapping) else {}
    peer = peer_nic if isinstance(peer_nic, Mapping) else {}

    expected_bw = float(cls_spec["expected_bw_bidir_GB_s"])
    expected_rtt = float(cls_spec["expected_rtt_p50_us"])
    # Exact §4.3 RTT threshold: max(2.0 * p50, 600.0) for switched 10gbe, 2.0 * p50 for other classes
    # (widened slightly to 2.5x only when using pure-Python socket fallback).
    rtt_mult = 2.5 if backend == "python_fallback" else LINK_RTT_MAX_MULT
    if link_class == "10gbe":
        max_rtt = max(rtt_mult * expected_rtt, SWITCHED_10GBE_RTT_FLOOR_US)
    else:
        max_rtt = rtt_mult * expected_rtt

    diagnostics: list[str] = []
    notes: list[str] = []
    misbinds: list[str] = []
    wifi_detected = False

    # 1. Wi-Fi misbind detection
    local_wifi = bool(local_nic.get("is_wifi")) or str(local_nic.get("media", "")).lower() == "wifi"
    peer_wifi = bool(peer.get("is_wifi")) or str(peer.get("media", "")).lower() == "wifi"
    heuristic_wifi = (rtt_p50 is not None and rtt_p50 > 1200.0 and jitter_iqr > 300.0)
    if local_wifi or peer_wifi or heuristic_wifi:
        wifi_detected = True
        misbinds.append("wifi_misbind")
        rtt_disp = f"{rtt_p50:.1f}" if rtt_p50 is not None else "n/a"
        diagnostics.append(
            f"Wi-Fi / high-jitter link detected (local={local_nic.get('iface', 'unknown')}/{local_nic.get('media', 'unknown')}, "
            f"peer={peer.get('iface', 'unknown')}/{peer.get('media', 'unknown')}, rtt_p50={rtt_disp} us, jitter_iqr={jitter_iqr:.1f} us). "
            "Bind explicitly to the wired Ethernet/Thunderbolt interface."
        )

    # 2. 1000 Mb/s cable fallback on multi-gigabit Ethernet port
    if link_class in ("2.5gbe", "10gbe", "25gbe", "100gbe", "tb5_pcie_100gbe") and bw_bidir is not None and bw_bidir > 0.0 and bw_bidir < 0.11:
        misbinds.append("1000mbps_cable_fallback")
        diagnostics.append(
            f"Measured bandwidth {bw_bidir:.3f} GB/s indicates 1000 Mb/s negotiation on a {link_class} port "
            "(check Cat6a/DAC cable, switch port speed, and NIC link negotiation)."
        )

    # 3. Asymmetric MTU detection (exempt macOS DriverKit-AppleEthernetMLX5 hard MTU 2034 ceiling <-> jumbo peer >= 2034)
    l_mtu = int(local_nic.get("mtu") or 0)
    p_mtu = int(peer.get("mtu") or 0)
    if l_mtu > 0 and p_mtu > 0 and l_mtu != p_mtu:
        mlx5_mss_clamped = (
            (l_mtu == MACOS_MLX5_MAX_MTU and p_mtu >= MACOS_MLX5_MAX_MTU)
            or (p_mtu == MACOS_MLX5_MAX_MTU and l_mtu >= MACOS_MLX5_MAX_MTU)
        )
        if mlx5_mss_clamped:
            notes.append(
                f"macOS DriverKit-AppleEthernetMLX5 MTU ceiling ({MACOS_MLX5_MAX_MTU}) paired with peer MTU "
                f"{max(l_mtu, p_mtu)}; TCP MSS clamping ({min(l_mtu, p_mtu)} <-> {max(l_mtu, p_mtu)}) is valid."
            )
        else:
            misbinds.append("asymmetric_mtu")
            diagnostics.append(
                f"Asymmetric MTU detected (local={l_mtu} vs peer={p_mtu}); align both interfaces to matching MTU (e.g. 1500 or 9000)."
            )

    # 4. Quantitative class thresholds
    bw_ratio: Optional[float] = None
    if bw_bidir is not None:
        bw_ratio = (bw_bidir / expected_bw) if expected_bw > 0 else 1.0
        if bw_bidir < LINK_BW_MIN_RATIO * expected_bw:
            diagnostics.append(
                f"Link bandwidth {bw_bidir:.3f} GB/s is {bw_ratio * 100.0:.1f}% of {link_class} baseline ({expected_bw:.3f} GB/s; threshold >= 80%)."
            )
    if rtt_p50 is not None and rtt_p50 > max_rtt:
        diagnostics.append(
            f"Link RTT p50 {rtt_p50:.1f} us exceeds {link_class} ceiling ({max_rtt:.1f} us)."
        )

    below_hard_floor = (
        (bw_bidir is not None and bw_bidir < HARD_FLOOR_BW_GB_S)
        or (rtt_p50 is not None and rtt_p50 > HARD_FLOOR_RTT_US)
    )
    suboptimal_fabric = bool(below_hard_floor or (require_wired and wifi_detected))
    degraded = bool(diagnostics)
    strict_fail = bool((strict and degraded) or suboptimal_fabric)

    return {
        "status": "WARN" if degraded else "OK",
        "ok": not strict_fail,
        "strict_fail": strict_fail,
        "suboptimal_fabric": suboptimal_fabric,
        "link_class": link_class,
        "bw_ratio": None if bw_ratio is None else round(bw_ratio, 4),
        "rtt_p50_us": None if rtt_p50 is None else round(rtt_p50, 2),
        "max_healthy_rtt_us": round(max_rtt, 2),
        "misbinds": misbinds,
        "diagnostics": diagnostics,
        "notes": notes,
    }
