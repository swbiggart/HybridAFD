# SPDX-License-Identifier: Apache-2.0
"""Layer 3 symmetric post-benchmark diagnostic comparing live telemetry vs predicted_benchmark.v1."""
from __future__ import annotations

from typing import Any
from collections.abc import Mapping

WARNING_BAND_MULTIPLIER = 1.25


def _eval_metric(
    name: str,
    measured: float | None,
    predicted: float | None,
    band_pct: float | None,
    *,
    informational: bool = False,
) -> dict[str, Any] | None:
    """Evaluate one metric symmetrically: warn when |measured - predicted| / predicted > 1.25 * band_pct."""
    if measured is None or predicted is None or band_pct is None:
        return None
    m = float(measured)
    p = float(predicted)
    if p <= 0.0:
        return None
    rel_err = (m - p) / p
    abs_err_pct = abs(rel_err) * 100.0
    warn_pct = WARNING_BAND_MULTIPLIER * float(band_pct)
    exceeded = abs_err_pct > warn_pct
    status = "INFO" if informational else ("WARN" if exceeded else "OK")
    return {
        "metric": name,
        "measured": round(m, 4),
        "predicted": round(p, 4),
        "delta_pct": round(rel_err * 100.0, 2),
        "band_pct": round(float(band_pct), 2),
        "warn_threshold_pct": round(warn_pct, 2),
        "status": status,
        "informational": informational,
    }


def _rank_culprits(
    warnings: list[dict[str, Any]],
    telemetry: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Rank likely root-cause culprits from available optional live telemetry."""
    if not warnings:
        return []
    culprits: list[tuple[int, str, str]] = []

    if telemetry.get("swap_used_mb") is not None and float(telemetry["swap_used_mb"]) > 0.0:
        culprits.append((
            100,
            "os_swap_active",
            f"Active OS swap detected ({float(telemetry['swap_used_mb']):.1f} MB); check wired memory limit and split headroom.",
        ))
    if telemetry.get("low_power_mode") is True:
        culprits.append((
            95,
            "low_power_mode",
            "Host Low Power Mode is active, throttling GPU/memory clocks.",
        ))
    if telemetry.get("gpu_throttle_reasons"):
        culprits.append((
            92,
            "gpu_thermal_or_power_throttle",
            f"GPU clock throttling active ({telemetry['gpu_throttle_reasons']}).",
        ))
    if telemetry.get("wired_limit_mb") is not None and int(telemetry["wired_limit_mb"]) != 0:
        culprits.append((
            90,
            "wired_memory_limit_active",
            f"iogpu.wired_limit_mb={telemetry['wired_limit_mb']} (expected 0).",
        ))
    if telemetry.get("link_misbind"):
        culprits.append((
            88,
            "fabric_nic_misbind",
            f"Fabric misbind detected ({telemetry['link_misbind']}); verify wired NIC binding and MTU.",
        ))
    expected_sha = telemetry.get("expected_tuning_sha256")
    actual_sha = telemetry.get("tuning_sha256")
    if expected_sha and actual_sha and str(expected_sha) != str(actual_sha):
        culprits.append((
            82,
            "tuning_digest_mismatch",
            f"Live tuning digest ({str(actual_sha)[:12]}) differs from planned digest ({str(expected_sha)[:12]}).",
        ))
    elif telemetry.get("tuning_loaded") is False:
        culprits.append((
            80,
            "missing_tuning_table",
            "Kernel tuning table was not loaded; running with unoptimized fallback kernels.",
        ))

    if telemetry.get("drafter_expected_accept") is not None and telemetry.get("drafter_accept_rate") is not None:
        exp_a = float(telemetry["drafter_expected_accept"])
        act_a = float(telemetry["drafter_accept_rate"])
        if exp_a > 0.0 and abs(act_a - exp_a) / exp_a > 0.20:
            culprits.append((
                78,
                "drafter_accept_divergence",
                f"Speculative acceptance rate {act_a:.2f} diverged from prior {exp_a:.2f}.",
            ))
    elif telemetry.get("drafter_expected_enabled") is True and telemetry.get("drafter_mode") in ("none", "off", None):
        culprits.append((
            76,
            "drafter_disabled",
            "Speculative drafter was expected active but live telemetry reports drafter disabled.",
        ))

    if not culprits:
        culprits.append((
            40,
            "priors_or_unmeasured_variance",
            "Live telemetry shows no obvious thermal/swap/NIC fault; deviation may stem from workload prompt distribution or model priors.",
        ))

    culprits.sort(key=lambda x: (-x[0], x[1]))
    return [{"priority": p, "code": code, "detail": detail} for p, code, detail in culprits]


def compare_benchmark_vs_prediction(
    measured: Mapping[str, Any],
    predicted: Mapping[str, Any],
    *,
    telemetry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare live measured benchmark metrics against `predicted_benchmark.v1`.

    Applies per-field skip-if-absent so missing optional telemetry never errors,
    and checks deviations symmetrically at `|measured - predicted| / predicted > 1.25 * band_pct`.
    """
    checks: list[dict[str, Any]] = []
    skipped: list[str] = []

    dc1_p = predicted.get("decode_c1") or {}
    base_p = dc1_p.get("base") or {}
    c1_base_res = _eval_metric(
        "decode_c1.base",
        measured.get("decode_c1_base_tok_s"),
        base_p.get("tok_s"),
        base_p.get("band_pct"),
    )
    if c1_base_res is not None:
        checks.append(c1_base_res)
    else:
        skipped.append("decode_c1.base")

    spec_p = dc1_p.get("speculative")
    if isinstance(spec_p, Mapping):
        c1_spec_res = _eval_metric(
            "decode_c1.speculative",
            measured.get("decode_c1_speculative_tok_s"),
            spec_p.get("tok_s"),
            spec_p.get("band_pct"),
        )
        if c1_spec_res is not None:
            checks.append(c1_spec_res)
        else:
            skipped.append("decode_c1.speculative")

    # Batch decode
    pred_batch = predicted.get("decode_batch") or {}
    meas_batch = measured.get("decode_batch_tok_s") if isinstance(measured.get("decode_batch_tok_s"), Mapping) else {}
    for ck, cv in sorted(pred_batch.items(), key=lambda kv: int(kv[0])):
        mval = meas_batch.get(ck, meas_batch.get(int(ck)) if str(ck).isdigit() else None)
        res = _eval_metric(f"decode_batch.C={ck}", mval, cv.get("tok_s"), cv.get("band_pct"))
        if res is not None:
            checks.append(res)
        else:
            skipped.append(f"decode_batch.C={ck}")

    # Prefill
    meas_pf = measured.get("prefill") if isinstance(measured.get("prefill"), Mapping) else {}
    for row in predicted.get("prefill") or []:
        ptoks = row.get("prompt_tokens")
        mrow = meas_pf.get(str(ptoks), meas_pf.get(ptoks))
        if isinstance(mrow, Mapping):
            res_cold = _eval_metric(
                f"prefill.{ptoks}.cold_tok_s",
                mrow.get("cold_tok_s"),
                row.get("cold_tok_s"),
                row.get("band_pct"),
            )
            if res_cold is not None:
                checks.append(res_cold)
            res_warm = _eval_metric(
                f"prefill.{ptoks}.warm_ttft_s",
                mrow.get("warm_ttft_s"),
                row.get("warm_ttft_s"),
                row.get("warm_band_pct"),
                informational=True,
            )
            if res_warm is not None:
                checks.append(res_warm)
        else:
            skipped.append(f"prefill.{ptoks}")

    # Per-node memory
    pred_mem = predicted.get("node_memory_gib") or {}
    meas_mem = measured.get("node_memory_gib") if isinstance(measured.get("node_memory_gib"), Mapping) else {}
    for nid, pmem in sorted(pred_mem.items()):
        mmem = meas_mem.get(nid)
        if not isinstance(mmem, Mapping):
            skipped.append(f"node_memory_gib.{nid}")
            continue
        res_dev = _eval_metric(
            f"node_memory_gib.{nid}.device_peak_gib",
            mmem.get("device_peak_gib"),
            pmem.get("device_peak_gib"),
            pmem.get("band_pct"),
        )
        if res_dev is not None:
            checks.append(res_dev)
        else:
            skipped.append(f"node_memory_gib.{nid}.device_peak_gib")
        if pmem.get("host_rss_gib") is not None:
            res_rss = _eval_metric(
                f"node_memory_gib.{nid}.host_rss_gib",
                mmem.get("host_rss_gib"),
                pmem.get("host_rss_gib"),
                pmem.get("band_pct"),
            )
            if res_rss is not None:
                checks.append(res_rss)
            else:
                skipped.append(f"node_memory_gib.{nid}.host_rss_gib")

    warnings = [c for c in checks if c["status"] == "WARN"]
    culprits = _rank_culprits(warnings, telemetry or {})

    return {
        "status": "WARN" if warnings else "OK",
        "ok": len(warnings) == 0,
        "checked_count": len(checks),
        "warning_count": len(warnings),
        "skipped_fields": skipped,
        "checks": checks,
        "ranked_culprits": culprits,
    }
