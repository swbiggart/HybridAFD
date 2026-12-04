#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Public CI verifier for HybridAFD benchmark receipts (`hybridafd.benchmark.v1`).

Pure Python 3.9+ stdlib validator run by GitHub Actions on every PR and push.
Validates:
  1. `hybridafd.benchmark.v1` schema structure and required telemetry fields
  2. Zero-swap (`swap_mb == 0`), zero Metal reserve overflows, zero mid-pass growth
  3. Non-waivable simulated hardware cap enforcement (`max(peak, used) <= cap_gib`, plus per-GPU caps)
  4. Exact parity integrity (`parity.status == "exact"` with zero contradictory flags across C1/context/rewrite)
  5. Empirical roofline bounds, concurrency scaling, warm-prefix cache, and waiver hygiene
  6. Privacy & leak scrub (no RFC1918 LAN IPs, `.lan` hostnames, or local home paths)

Exit codes:
  0 — All receipts passed (0 hard fails)
  1 — One or more hard failures detected
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from cli.schemas import BENCHMARK_SCHEMA  # noqa: E402

NON_WAIVABLE_CHECKS = frozenset({
    "simulated_cap_gib",
    "swap_mb",
    "reserve_overflows",
    "parity_integrity",
    "privacy_hygiene",
    "schema",
})

HARD_DVFS_DROOP_MAX = 1.35
HARD_WIRE_COALESCE_MAX = 2.5
HARD_LIVE_DRAM_EFF_MIN_PCT = 30.0
HARD_WARM_TTFT_MAX_FRAC = 0.50

PRIVACY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_ip_192", re.compile(r"(?<!\d)192\.168\.\d+\.\d+(?!\d)")),
    ("private_ip_10", re.compile(r"(?<!\d)10\.\d+\.\d+\.\d+(?!\d)")),
    ("private_ip_172", re.compile(r"(?<!\d)172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+(?!\d)")),
    ("lan_hostname", re.compile(r"\b[a-zA-Z0-9_-]+\.lan\b", re.IGNORECASE)),
    ("home_path", re.compile(r"(?:/Users/|/home/|/srv/)")),
]

PARITY_KEY_RX = re.compile(r"(?:^|_)exact(?:_|$)|_parity$|_matched$|_enforced$")
PARITY_ALLOW_FALSE = frozenset({"matches_tp2_k20_reference"})
MATCHED_RX = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\b")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r} is forbidden")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r} is forbidden")
        out[k] = v
    return out


def _f(val: Any) -> float | None:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _scan_parity(obj: Any, path: str, hard_fails: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks, p = str(k), f"{path}.{k}"
            if isinstance(v, (dict, list)):
                _scan_parity(v, p, hard_fails)
            elif ks in PARITY_ALLOW_FALSE:
                continue
            elif PARITY_KEY_RX.search(ks):
                if v is not True:
                    hard_fails.append(f"parity_integrity: {p} must be True when status=='exact' (got {v!r})")
            elif ks == "matched":
                m = MATCHED_RX.match(str(v)) if isinstance(v, str) else None
                if not m or m.group(1) != m.group(2) or int(m.group(2)) == 0:
                    hard_fails.append(f"parity_integrity: {p} must be 'N/N' with N>0 (got {v!r})")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_parity(v, f"{path}[{i}]", hard_fails)


def _waived_checks(roofline: dict[str, Any]) -> tuple[set[str], list[str]]:
    waived: set[str] = set()
    errors: list[str] = []
    raw = roofline.get("waivers") or []
    if not isinstance(raw, list):
        return waived, ["metrics.roofline.waivers must be a list"]
    for idx, w in enumerate(raw):
        if not isinstance(w, dict):
            errors.append(f"waiver[{idx}] must be an object")
            continue
        chk = str(w.get("check") or w.get("id") or "").strip()
        reason = str(w.get("reason") or w.get("evidence") or w.get("note") or "").strip()
        if not chk:
            errors.append(f"waiver[{idx}] missing 'check' name")
            continue
        if chk in NON_WAIVABLE_CHECKS:
            errors.append(f"waiver_evidence: cannot waive non-waivable check '{chk}'")
            continue
        if len(reason) < 10:
            errors.append(f"waiver_evidence: waiver for '{chk}' needs concrete measured evidence (>=10 chars)")
            continue
        waived.add(chk)
    return waived, errors


def _check_sim_cap(
    *,
    label: str,
    sim: Any,
    targets: list[dict[str, Any]],
    gpus: int,
    hard_fails: list[str],
) -> None:
    if not isinstance(sim, dict):
        hard_fails.append(f"simulated_cap_gib: {label} declares simulated={sim!r} without cap_gib metadata object")
        return
    cap = _f(sim.get("cap_gib"))
    if cap is None or cap <= 0.0:
        hard_fails.append(f"simulated_cap_gib: {label} has missing or non-positive finite cap_gib ({sim.get('cap_gib')!r})")
        return
    if not targets:
        hard_fails.append(f"simulated_cap_gib: {label} has cap_gib={cap:.2f} GiB but no matching metrics.memory.nodes entry")
        return
    for mn in targets:
        nid = str(mn.get("node_id") or mn.get("kind") or label)
        has_peak = "peak_gib" in mn and mn.get("peak_gib") is not None
        has_used = "used_gib" in mn and mn.get("used_gib") is not None
        peak = _f(mn.get("peak_gib"))
        used = _f(mn.get("used_gib"))
        if has_peak and peak is None:
            hard_fails.append(f"simulated_cap_gib: {nid} has non-finite peak_gib ({mn.get('peak_gib')!r})")
            continue
        if has_used and used is None:
            hard_fails.append(f"simulated_cap_gib: {nid} has non-finite used_gib ({mn.get('used_gib')!r})")
            continue
        vals = [v for v in (peak, used) if v is not None]
        if not vals:
            hard_fails.append(f"simulated_cap_gib: {nid} missing numeric peak_gib/used_gib measurement")
            continue
        if min(vals) < 0.0:
            hard_fails.append(f"simulated_cap_gib: {nid} has negative memory measurement ({min(vals):.2f} GiB)")
            continue
        measured = max(vals)
        if measured > cap + 1e-6:
            hard_fails.append(
                f"simulated_cap_gib: {label} ({nid}) max(peak,used)={measured:.2f} GiB > cap={cap:.2f} GiB"
            )
        per_gpu = mn.get("per_gpu_peak_gib")
        effective_gpus = max(gpus, len(per_gpu) if isinstance(per_gpu, list) else 0)
        if effective_gpus > 1:
            raw_per_cap = sim.get("per_gpu_cap_gib")
            if raw_per_cap is not None:
                per_cap = _f(raw_per_cap)
                if per_cap is None or per_cap <= 0.0:
                    hard_fails.append(f"simulated_cap_gib: {label} invalid per_gpu_cap_gib ({raw_per_cap!r})")
                    continue
                if per_cap * float(effective_gpus) > cap + 1e-6:
                    hard_fails.append(
                        f"simulated_cap_gib: {label} per_gpu_cap_gib={per_cap:.2f} * {effective_gpus} > cap_gib={cap:.2f}"
                    )
                    continue
            else:
                per_cap = cap / float(effective_gpus)
            if not isinstance(per_gpu, list) or len(per_gpu) < effective_gpus:
                hard_fails.append(
                    f"simulated_cap_gib: multi-GPU simulated {label} ({effective_gpus} GPUs) must record per_gpu_peak_gib list"
                )
                continue
            for gi, gval in enumerate(per_gpu):
                gv = _f(gval)
                if gv is None or gv < 0.0:
                    hard_fails.append(f"simulated_cap_gib: {label} GPU[{gi}] has invalid per_gpu_peak_gib ({gval!r})")
                elif gv > per_cap + 1e-6:
                    hard_fails.append(
                        f"simulated_cap_gib: {label} GPU[{gi}] peak={gv:.2f} GiB > per_gpu_cap={per_cap:.2f} GiB"
                    )


def validate_receipt_data(data: Any, *, raw_text: str | None = None, name: str = "<receipt>") -> dict[str, Any]:
    hard_fails: list[str] = []
    soft_warns: list[str] = []

    if not isinstance(data, dict):
        return {
            "name": name,
            "id": None,
            "ok": False,
            "hard_fails": [f"schema: receipt root must be a JSON object (got {type(data).__name__})"],
            "soft_warns": [],
            "waivers": [],
        }

    # 1. Privacy scrub on BOTH raw text and decoded JSON representation (catches \u-escaped literals)
    blobs = [json.dumps(data, ensure_ascii=False)]
    if raw_text is not None:
        blobs.append(raw_text)
    seen_priv: set[tuple[str, str]] = set()
    for blob in blobs:
        for label, rx in PRIVACY_PATTERNS:
            m = rx.search(blob)
            if m:
                key = (label, m.group(0))
                if key not in seen_priv:
                    seen_priv.add(key)
                    hard_fails.append(f"privacy_hygiene ({label}): forbidden literal {m.group(0)!r}")

    # 2. Core schema checks
    if data.get("schema") != BENCHMARK_SCHEMA:
        hard_fails.append(f"schema: expected {BENCHMARK_SCHEMA!r}, got {data.get('schema')!r}")
    for key in ("id", "rig", "topology", "config", "metrics"):
        if not isinstance(data.get(key), (dict, str)) or not data.get(key):
            hard_fails.append(f"schema: missing required top-level field '{key}'")

    rig = data.get("rig") if isinstance(data.get("rig"), dict) else {}
    topo = data.get("topology") if isinstance(data.get("topology"), dict) else {}
    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    mt = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    nodes = topo.get("nodes") if isinstance(topo.get("nodes"), list) else []
    if not nodes:
        hard_fails.append("schema: topology.nodes must be a non-empty list")

    c1 = mt.get("c1") if isinstance(mt.get("c1"), dict) else {}
    c1_tps = _f(c1.get("pooled_tok_s"))
    if c1_tps is None:
        c1_tps = _f(c1.get("mean_tok_s"))
    if c1_tps is None or c1_tps <= 0.0:
        hard_fails.append("schema: metrics.c1.pooled_tok_s must be a finite positive number")

    # 3. Zero swap & zero Metal reserve overflows (non-waivable, rejects NaN/Inf/negative)
    mem = mt.get("memory") if isinstance(mt.get("memory"), dict) else {}
    mem_nodes = mem.get("nodes") if isinstance(mem.get("nodes"), list) else []
    if not mem_nodes:
        hard_fails.append("schema: metrics.memory.nodes must be a non-empty list")

    if "swap_mb" not in mem or mem.get("swap_mb") is None:
        hard_fails.append("swap_mb: metrics.memory.swap_mb is required")
    else:
        swap_val = _f(mem.get("swap_mb"))
        if swap_val is None or swap_val < 0.0 or swap_val > 0.0:
            hard_fails.append(f"swap_mb: metrics.memory.swap_mb must be finite 0.0 (got {mem.get('swap_mb')!r})")

    for skey, raw_sv in mem.items():
        if skey == "swap_mb" or "swap" not in str(skey).lower() or raw_sv is None:
            continue
        sv = _f(raw_sv)
        if sv is None or sv < 0.0 or sv > 0.0:
            hard_fails.append(f"swap_mb: metrics.memory.{skey} must be finite 0.0 (got {raw_sv!r})")

    for mn in mem_nodes:
        if not isinstance(mn, dict):
            continue
        nid = str(mn.get("node_id") or mn.get("kind") or "node")
        for skey, raw_sv in mn.items():
            if "swap" in str(skey).lower() and raw_sv is not None:
                sv = _f(raw_sv)
                if sv is None or sv < 0.0 or sv > 0.0:
                    hard_fails.append(f"swap_mb: node {nid}.{skey} must be finite 0.0 (got {raw_sv!r})")
        for mkey in ("used_gib", "peak_gib"):
            if mkey in mn and mn.get(mkey) is not None:
                mv = _f(mn.get(mkey))
                if mv is None or mv < 0.0:
                    hard_fails.append(f"schema: node {nid}.{mkey} must be finite >= 0 (got {mn.get(mkey)!r})")

    if "reserve_overflows" not in mem or mem.get("reserve_overflows") is None:
        hard_fails.append("reserve_overflows: metrics.memory.reserve_overflows is required")
    else:
        overflows = _f(mem.get("reserve_overflows"))
        if overflows is None or overflows < 0.0 or overflows > 0.0:
            hard_fails.append(f"reserve_overflows: must be finite 0 (got {mem.get('reserve_overflows')!r})")

    if "max_mid_pass_growth_bytes" not in mem or mem.get("max_mid_pass_growth_bytes") is None:
        hard_fails.append("reserve_overflows: metrics.memory.max_mid_pass_growth_bytes is required")
    else:
        growth = _f(mem.get("max_mid_pass_growth_bytes"))
        if growth is None or growth < 0.0 or growth > 0.0:
            hard_fails.append(
                f"reserve_overflows: max_mid_pass_growth_bytes must be finite 0 (got {mem.get('max_mid_pass_growth_bytes')!r})"
            )

    # 4. Simulated hardware cap enforcement (non-waivable; checks BOTH topology.nodes[].simulated AND rig.simulated)
    mem_by_id = {
        str(mn.get("node_id") or ""): mn for mn in mem_nodes if isinstance(mn, dict) and mn.get("node_id")
    }
    mem_by_kind: dict[str, list[dict[str, Any]]] = {}
    for mn in mem_nodes:
        if isinstance(mn, dict):
            k = str(mn.get("kind") or "").lower()
            mem_by_kind.setdefault(k, []).append(mn)

    checked_node_sim = False
    for tn in nodes:
        if not isinstance(tn, dict):
            continue
        sim = tn.get("simulated")
        if sim is None or sim is False:
            continue
        checked_node_sim = True
        nid = str(tn.get("id") or "")
        nkind = str(tn.get("kind") or "").lower()
        targets = [mem_by_id[nid]] if nid in mem_by_id else mem_by_kind.get(nkind, [])
        gpus_f = _f(tn.get("gpus"))
        gpus = int(gpus_f) if (gpus_f is not None and gpus_f >= 1) else 1
        _check_sim_cap(
            label=f"node '{nid or nkind}'",
            sim=sim,
            targets=targets,
            gpus=gpus if nkind == "cuda" else 1,
            hard_fails=hard_fails,
        )

    rig_sim = rig.get("simulated")
    if rig_sim is not None and rig_sim is not False:
        if isinstance(rig_sim, dict) and rig_sim.get("cap_gib") is not None:
            sim_desc = f"{rig_sim.get('target') or ''} {rig_sim.get('host_device') or ''} {rig_sim.get('kind') or ''}".lower()
            is_metal_sim = any(
                tok in sim_desc for tok in ("mac", "studio", "apple", "metal", "m1", "m2", "m3", "m4", "m5", "ultra")
            ) and not any(tok in sim_desc for tok in ("rtx", "gb10", "spark", "cuda", "blackwell", "5090", "6000"))
            target_kind = "metal" if is_metal_sim else "cuda"
            coord_nodes = [n for n in nodes if isinstance(n, dict) and str(n.get("kind") or "").lower() == target_kind]
            gpus_f = _f(coord_nodes[0].get("gpus")) if coord_nodes else None
            gpus = int(gpus_f) if (gpus_f is not None and gpus_f >= 1) else 1
            _check_sim_cap(
                label="rig.simulated",
                sim=rig_sim,
                targets=mem_by_kind.get(target_kind, []),
                gpus=gpus if target_kind == "cuda" else 1,
                hard_fails=hard_fails,
            )
        elif not checked_node_sim:
            hard_fails.append(
                f"simulated_cap_gib: rig.simulated={rig_sim!r} declared without cap_gib on rig or topology.nodes[]"
            )

    # 5. Exact parity integrity (non-waivable; deny-by-default recursive scan across c1/parity/context/long_context)
    par = mt.get("parity") if isinstance(mt.get("parity"), dict) else {}
    pstatus = str(par.get("status") or "").strip().lower()
    if pstatus != "exact":
        hard_fails.append(f"parity_integrity: metrics.parity.status must be 'exact' (got {pstatus!r})")

    for section in ("c1", "parity", "context", "long_context"):
        if section in mt and mt[section] is not None:
            _scan_parity(mt[section], f"metrics.{section}", hard_fails)

    # 5b. Cross-check C=1 prompt & copy-rewrite SHAs against parity.undrafted_shas when exact_vs_undrafted
    if "undrafted_shas" in par and (pstatus == "exact" or par.get("exact_vs_undrafted") is True):
        undrafted_shas = par.get("undrafted_shas")
        if not isinstance(undrafted_shas, dict) or not undrafted_shas:
            hard_fails.append("parity_integrity: metrics.parity.undrafted_shas must be a non-empty object when present")
        else:
            prompts_raw = c1.get("prompts")
            prompt_map: dict[str, dict[str, Any]] = {}
            if isinstance(prompts_raw, list):
                for pr in prompts_raw:
                    if isinstance(pr, dict) and pr.get("id"):
                        prompt_map[str(pr["id"])] = pr
            elif isinstance(prompts_raw, dict):
                for pid, pr in prompts_raw.items():
                    if isinstance(pr, dict):
                        prompt_map[str(pid)] = pr
            for pid, pr in prompt_map.items():
                psha = str(pr.get("sha256") or pr.get("sha256_16") or "").strip().lower()
                if pid in undrafted_shas:
                    ref_sha = str(undrafted_shas.get(pid) or "").strip().lower()
                    if len(psha) < 8 or len(ref_sha) < 8:
                        hard_fails.append(
                            f"parity_integrity: metrics.c1.prompts['{pid}'] / undrafted_shas['{pid}'] SHA must be >= 8 hex chars"
                        )
                    elif not (psha.startswith(ref_sha) or ref_sha.startswith(psha)):
                        hard_fails.append(
                            f"parity_integrity: metrics.c1.prompts['{pid}'].sha256 ({psha}) != metrics.parity.undrafted_shas['{pid}'] ({ref_sha})"
                        )
            for rw_key in ("copy_rewrite", "copy_rewrite_verification"):
                if rw_key in undrafted_shas:
                    rw_ref = str(undrafted_shas.get(rw_key) or "").strip().lower()
                    rw_obj = c1.get("copy_rewrite_verification") if isinstance(c1.get("copy_rewrite_verification"), dict) else {}
                    rw_sha = str(
                        c1.get("copy_rewrite_sha256_16")
                        or c1.get("copy_rewrite_sha256")
                        or rw_obj.get("sha256")
                        or rw_obj.get("sha256_16")
                        or ""
                    ).strip().lower()
                    if len(rw_ref) < 8 or len(rw_sha) < 8:
                        hard_fails.append(
                            f"parity_integrity: {rw_key} SHA missing or < 8 chars (got {rw_sha!r} vs ref {rw_ref!r})"
                        )
                    elif not (rw_sha.startswith(rw_ref) or rw_ref.startswith(rw_sha)):
                        hard_fails.append(
                            f"parity_integrity: copy_rewrite SHA ({rw_sha}) != metrics.parity.undrafted_shas['{rw_key}'] ({rw_ref})"
                        )

    # 5c. Non-waivable Fast Context Policy (§2):
    #   - No 512K or 1M cold prefill sweeps in standard release certification.
    #   - Every full Gate 5 receipt must include >= 2 measured context rows across
    #     metrics.context or metrics.long_context[], including real measured rows for
    #     ^8k\b (prompt_tokens >= 7500, cold_ttft_s > 0, warm_ttft_s >= 0) and
    #     ^32k\b (prompt_tokens >= 30000, cold_ttft_s > 0, warm_ttft_s >= 0).
    #   - Require non-waivable metrics.capacity_proof ONLY when config.max_context >= 262144
    #     or explicit claims_long_context: true is set, with context_tokens >= max(262144, max_context).
    ctx_map = mt.get("context") if isinstance(mt.get("context"), dict) else {}
    lc_list = mt.get("long_context") if isinstance(mt.get("long_context"), list) else []

    ctx_rows_all: list[tuple[str, dict[str, Any], str]] = []
    for ck, cv in ctx_map.items():
        if isinstance(cv, dict):
            ctx_rows_all.append((str(ck), cv, f"metrics.context.{ck}"))
    for idx, row in enumerate(lc_list):
        if isinstance(row, dict):
            lbl = str(row.get("label") or row.get("actual_tokens_label") or f"row_{idx}")
            ctx_rows_all.append((lbl, row, f"metrics.long_context[{idx}]"))

    def _is_measured_ctx_row(cv: dict[str, Any], min_tokens: int) -> bool:
        pt = _f(cv.get("prompt_tokens"))
        ct = _f(cv.get("cold_ttft_s"))
        wt = _f(cv.get("warm_ttft_s"))
        return (
            pt is not None and pt >= min_tokens
            and ct is not None and ct > 0.0
            and wt is not None and wt >= 0.0
        )

    for lbl, cv, path_prefix in ctx_rows_all:
        pt_v = _f(cv.get("prompt_tokens"))
        ct_v = _f(cv.get("cold_ttft_s"))
        if pt_v is None or pt_v <= 0.0:
            hard_fails.append(f"context_policy: {path_prefix}.prompt_tokens must be a finite number > 0 (got {cv.get('prompt_tokens')!r})")
        if ct_v is not None and ct_v > 0.0 and (
            (pt_v is not None and pt_v >= 500000.0)
            or re.match(r"^(512k|1m)\b", lbl.strip(), re.IGNORECASE)
        ):
            hard_fails.append(
                f"context_policy: {path_prefix} ({lbl}) violates 512K/1M cold prefill ban (prompt_tokens={pt_v}, cold_ttft_s={ct_v})"
            )

    if len(ctx_rows_all) < 2:
        hard_fails.append(
            f"context_policy: at least 2 measured context rows required across metrics.context/long_context (got {len(ctx_rows_all)})"
        )
    else:
        has_8k = any(
            re.match(r"^8k\b", lb.strip(), re.IGNORECASE) and _is_measured_ctx_row(cv, 7500)
            for lb, cv, _ in ctx_rows_all
        )
        has_32k = any(
            re.match(r"^32k\b", lb.strip(), re.IGNORECASE) and _is_measured_ctx_row(cv, 30000)
            for lb, cv, _ in ctx_rows_all
        )
        if not has_8k or not has_32k:
            norm_labels = [lb.strip() for lb, _, _ in ctx_rows_all]
            hard_fails.append(
                f"context_policy: measured context rows must include real ^8k\\b (>=7500 tok) and ^32k\\b (>=30000 tok) cold+warm measurements (got {norm_labels})"
            )

    raw_max_ctx = cfg.get("max_context")
    max_ctx_val: float | None = None
    if raw_max_ctx is not None:
        max_ctx_val = _f(raw_max_ctx)
        if max_ctx_val is None or max_ctx_val <= 0.0:
            hard_fails.append(
                f"context_policy: config.max_context must be a finite positive number when present (got {raw_max_ctx!r})"
            )
    claims_lc = bool(data.get("claims_long_context") is True or cfg.get("claims_long_context") is True)
    if (max_ctx_val is not None and max_ctx_val >= 262144) or claims_lc:
        required_cp_tok = max(262144, int(max_ctx_val)) if (max_ctx_val is not None and max_ctx_val >= 262144) else 262144
        cp = mt.get("capacity_proof")
        if not isinstance(cp, dict):
            hard_fails.append(
                "context_policy: metrics.capacity_proof is required when config.max_context >= 262144 or claims_long_context is true"
            )
        else:
            cp_tok = cp.get("context_tokens")
            if isinstance(cp_tok, bool) or not isinstance(cp_tok, int) or cp_tok < required_cp_tok:
                hard_fails.append(
                    f"context_policy: metrics.capacity_proof.context_tokens must be an integer >= {required_cp_tok} (got {cp_tok!r})"
                )
            cp_kv = _f(cp.get("kv_alloc_gib"))
            if cp_kv is None or cp_kv <= 0.0:
                hard_fails.append(
                    f"context_policy: metrics.capacity_proof.kv_alloc_gib must be a finite number > 0 (got {cp.get('kv_alloc_gib')!r})"
                )
            cp_swap = _f(cp.get("swap_mb"))
            if cp_swap is None or cp_swap != 0.0:
                hard_fails.append(
                    f"context_policy: metrics.capacity_proof.swap_mb must be 0.0 (got {cp.get('swap_mb')!r})"
                )

    # 6. Gate 5 empirical roofline & scaling bounds
    rf = mt.get("roofline") if isinstance(mt.get("roofline"), dict) else {}
    if not rf:
        hard_fails.append("schema: metrics.roofline object is required")
    waived, w_errs = _waived_checks(rf)
    hard_fails.extend(w_errs)

    rf_status = str(rf.get("status") or "").strip().lower()
    if rf_status not in ("pass", "warn", "waived"):
        hard_fails.append(f"gate5_roofline: metrics.roofline.status must be pass/warn/waived (got {rf.get('status')!r})")

    floors = rf.get("empirical_floors") if isinstance(rf.get("empirical_floors"), dict) else {}
    pathologies = rf.get("pathologies") if isinstance(rf.get("pathologies"), dict) else {}

    def _first_numeric(candidates: list[tuple[dict[str, Any], str, str]]) -> float | None:
        for container, key, path in candidates:
            if key in container and container[key] is not None:
                val = _f(container[key])
                if val is None:
                    hard_fails.append(f"gate5_roofline: {path} must be a finite number (got {container[key]!r})")
                    return None
                return val
        return None

    dvfs = _first_numeric([
        (floors, "dvfs_droop_ratio", "metrics.roofline.empirical_floors.dvfs_droop_ratio"),
        (pathologies, "dvfs_droop_ratio", "metrics.roofline.pathologies.dvfs_droop_ratio"),
    ])
    if dvfs is not None and dvfs > HARD_DVFS_DROOP_MAX and "dvfs_droop_ratio" not in waived:
        hard_fails.append(f"dvfs_droop_ratio: {dvfs:.2f}x > {HARD_DVFS_DROOP_MAX}x")

    wcr = _first_numeric([
        (floors, "wire_coalescing_ratio", "metrics.roofline.empirical_floors.wire_coalescing_ratio"),
        (pathologies, "wire_coalescing_ratio", "metrics.roofline.pathologies.wire_coalescing_ratio"),
    ])
    if wcr is not None and wcr > HARD_WIRE_COALESCE_MAX and "wire_coalescing_ratio" not in waived and "rpc_wire_ratio" not in waived:
        hard_fails.append(f"wire_coalescing_ratio: {wcr:.2f}x > {HARD_WIRE_COALESCE_MAX}x")

    live_dram = _first_numeric([
        (rf, "live_dram_efficiency_pct", "metrics.roofline.live_dram_efficiency_pct"),
        (pathologies, "live_dram_eff_pct", "metrics.roofline.pathologies.live_dram_eff_pct"),
        (pathologies, "live_dram_efficiency_pct", "metrics.roofline.pathologies.live_dram_efficiency_pct"),
    ])
    if live_dram is not None and live_dram < HARD_LIVE_DRAM_EFF_MIN_PCT and "live_dram_eff" not in waived:
        hard_fails.append(f"live_dram_eff: {live_dram:.1f}% < {HARD_LIVE_DRAM_EFF_MIN_PCT:.0f}%")

    dram_eff = _first_numeric([(rf, "dram_efficiency_pct", "metrics.roofline.dram_efficiency_pct")])
    if dram_eff is not None and dram_eff < 80.0 and "dram_efficiency_pct" not in waived:
        soft_warns.append(f"dram_efficiency_pct: {dram_eff:.1f}% (< 80% advisory target)")

    # Concurrency scaling sanity
    conc_rows = mt.get("concurrency") if isinstance(mt.get("concurrency"), list) else []
    by_c: dict[int, float] = {}
    for row in conc_rows:
        if isinstance(row, dict) and row.get("concurrency") is not None:
            cf = _f(row.get("concurrency"))
            agg = _f(row.get("agg_tok_s"))
            if cf is not None and cf >= 1 and agg is not None:
                by_c[int(cf)] = agg
    if c1_tps is not None and "concurrency_scaling" not in waived:
        if cfg.get("pingpong") and 2 in by_c and by_c[2] < c1_tps * 0.99:
            hard_fails.append(f"concurrency_scaling: C=2 ({by_c[2]:.2f}) < C=1 ({c1_tps:.2f}) with ping-pong enabled")
        if 8 in by_c and by_c[8] < c1_tps * 0.99:
            hard_fails.append(f"concurrency_scaling: C=8 ({by_c[8]:.2f}) < C=1 ({c1_tps:.2f})")

    # Long-context warm prefix cache check (applied identically to both metrics.context and metrics.long_context[])
    if "prefill_roofline" not in waived:
        for lbl, cv, path_prefix in ctx_rows_all:
            cold_t = _first_numeric([(cv, "cold_ttft_s", f"{path_prefix}.cold_ttft_s")])
            warm_t = _first_numeric([(cv, "warm_ttft_s", f"{path_prefix}.warm_ttft_s")])
            ptok = _first_numeric([(cv, "prompt_tokens", f"{path_prefix}.prompt_tokens")])
            is_long_row = (ptok is not None and ptok >= 7500) or bool(
                re.match(r"^(8|16|32|64|80|128|131|256|262)k\b", lbl.strip(), re.IGNORECASE)
            )
            if is_long_row and cold_t is not None and warm_t is not None and cold_t > 0 and (warm_t / cold_t) > HARD_WARM_TTFT_MAX_FRAC:
                hard_fails.append(
                    f"prefill_roofline: {lbl} warm_ttft={warm_t:.3f}s > 50% of cold_ttft={cold_t:.3f}s"
                )

    return {
        "name": name,
        "id": data.get("id"),
        "ok": len(hard_fails) == 0,
        "hard_fails": hard_fails,
        "soft_warns": soft_warns,
        "waivers": sorted(waived),
    }


def _collect_paths(targets: list[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in targets:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(fp for fp in p.rglob("*") if fp.is_file() and fp.suffix.lower() == ".json"))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Receipt path not found: {raw}")
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate HybridAFD benchmark receipts (schema, roofline bounds, zero swap, exact parity)")
    ap.add_argument("paths", nargs="+", help="Receipt JSON file(s) or directory of receipts")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON summary")
    args = ap.parse_args(argv)

    try:
        files = _collect_paths(args.paths)
    except FileNotFoundError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    if not files:
        print("[FAIL] No receipt JSON files found", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    for fp in files:
        try:
            raw_text = fp.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            results.append({"name": fp.name, "id": None, "ok": False, "hard_fails": [f"unreadable receipt: {exc}"], "soft_warns": [], "waivers": []})
            continue
        try:
            data = json.loads(
                raw_text,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            results.append({"name": fp.name, "id": None, "ok": False, "hard_fails": [f"invalid JSON: {exc}"], "soft_warns": [], "waivers": []})
            continue
        results.append(validate_receipt_data(data, raw_text=raw_text, name=fp.name))

    failed = [r for r in results if not r["ok"]]
    if args.as_json:
        print(json.dumps({"ok": len(failed) == 0, "checked": len(results), "failed": len(failed), "results": results}, indent=2))
    else:
        for r in results:
            tag = "PASS" if r["ok"] else "FAIL"
            w_str = f" (warns={len(r['soft_warns'])}, waivers={len(r['waivers'])})" if (r["soft_warns"] or r["waivers"]) else ""
            print(f"[{tag}] {r['name']}{w_str}")
            for hf in r["hard_fails"]:
                print(f"  [HARD FAIL] {hf}")
        print(f"Validated {len(results)} receipt(s): {len(results) - len(failed)} passed, {len(failed)} failed.")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
