#!/usr/bin/env python3
"""Compare new/updated HybridAFD benchmark receipts against existing SIM / champion receipts,
and surface stale receipts when kernel or tuning files change.

Outputs crisp Markdown (used by the GitHub Actions sticky PR comment)
or structured `--json`. Zero third-party dependencies (Python 3.9+ stdlib only).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from collections.abc import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli.receipt_evidence import loads as load_receipt, unpack
from cli.schemas import BENCHMARK_SCHEMA, HISTORICAL_BENCHMARK_SCHEMAS
from tools.affected_benchmarks import (
    compute_affected,
    extract_receipt_fingerprint,
    extract_receipt_numerics_fingerprint,
    extract_receipt_performance_fingerprint,
    extract_reverified_fingerprint,
    load_catalog_data,
    verify_receipt_fingerprint,
)
from tools.preflight import _receipt_model_key, _receipt_rig_key, is_simulated_receipt


def _extract_c1_tok_s(receipt: dict[str, Any]) -> float | None:
    mt = receipt.get("metrics") or {}
    c1 = mt.get("c1") or {}
    for key in ("pooled_tok_s", "code_tok_s", "math_tok_s"):
        val = c1.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0:
            return float(val)
    rw = c1.get("rewrite")
    if isinstance(rw, dict):
        val = rw.get("decode_tok_s")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0:
            return float(val)
    prompts = c1.get("prompts")
    if isinstance(prompts, dict):
        vals = [
            float(p["decode_tok_s"])
            for p in prompts.values()
            if isinstance(p, dict)
            and isinstance(p.get("decode_tok_s"), (int, float))
            and not isinstance(p.get("decode_tok_s"), bool)
            and float(p["decode_tok_s"]) > 0
        ]
        if vals:
            return round(sum(vals) / len(vals), 2)
    return None


def _extract_c_star(receipt: dict[str, Any]) -> tuple[float | None, int | None]:
    mt = receipt.get("metrics") or {}
    best_tps: float | None = None
    best_c: int | None = None
    for row in mt.get("concurrency") or []:
        if not isinstance(row, dict):
            continue
        tps = row.get("agg_tok_s")
        conc = row.get("concurrency")
        if isinstance(tps, (int, float)) and not isinstance(tps, bool):
            if best_tps is None or float(tps) > best_tps:
                best_tps = float(tps)
                best_c = int(conc) if isinstance(conc, int) and not isinstance(conc, bool) else None
    b32 = mt.get("b32")
    if isinstance(b32, dict):
        tps = b32.get("agg_tok_s")
        batch = b32.get("batch", 32)
        if isinstance(tps, (int, float)) and not isinstance(tps, bool):
            if best_tps is None or float(tps) > best_tps:
                best_tps = float(tps)
                best_c = int(batch) if isinstance(batch, int) and not isinstance(batch, bool) else 32
    if best_tps is None:
        c1 = _extract_c1_tok_s(receipt)
        if c1 is not None:
            return c1, 1
    return best_tps, best_c


def _extract_memory_footprint(receipt: dict[str, Any]) -> tuple[float | None, float | None]:
    mem = (receipt.get("metrics") or {}).get("memory") or {}
    nodes = mem.get("nodes") or []
    cuda_total = 0.0
    cuda_seen = False
    metal_total = 0.0
    metal_seen = False
    for n in nodes:
        if not isinstance(n, dict):
            continue
        val = n.get("peak_gib") if n.get("peak_gib") is not None else n.get("used_gib")
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        kind = str(n.get("kind") or "").lower()
        if kind == "metal":
            metal_total += float(val)
            metal_seen = True
        elif kind == "cuda":
            cuda_total += float(val)
            cuda_seen = True
    return (round(cuda_total, 2) if cuda_seen else None, round(metal_total, 2) if metal_seen else None)


def _evaluate_gates_1_to_5(receipt: dict[str, Any]) -> dict[str, Any]:
    g1_ok = (
        isinstance(receipt, dict)
        and receipt.get("schema") in HISTORICAL_BENCHMARK_SCHEMAS
        and all(bool(receipt.get(k)) for k in ("id", "title", "rig", "topology", "config", "metrics"))
    )
    mt = receipt.get("metrics") or {}
    parity = mt.get("parity")
    if isinstance(parity, dict):
        g2_ok = str(parity.get("status") or "").strip().lower() == "exact"
        g2_detail = str(parity.get("summary") or parity.get("status") or "unknown")
    else:
        g2_ok = False
        g2_detail = "missing metrics.parity"
    mem = mt.get("memory") or {}
    swap_mb = mem.get("swap_mb")
    overflows = mem.get("reserve_overflows")
    swap_ok = swap_mb is not None and not isinstance(swap_mb, bool) and float(swap_mb) <= 0.0
    ovf_ok = overflows is None or (not isinstance(overflows, bool) and int(overflows) == 0)
    g3_ok = bool(swap_ok and ovf_ok)
    g3_detail = f"swap={swap_mb}MB overflows={overflows if overflows is not None else 0}"
    c1 = _extract_c1_tok_s(receipt)
    g4_ok = c1 is not None and c1 > 0.0
    g4_detail = f"C=1 {c1:.1f} tok/s" if c1 is not None else "missing C=1 throughput"
    rf = mt.get("roofline")
    if isinstance(rf, dict):
        rf_status = str(rf.get("status") or "").strip().lower()
        g5_ok = rf_status in ("pass", "warn")
        g5_status = rf_status if rf_status in ("pass", "warn", "fail") else "missing"
    else:
        g5_ok = False
        g5_status = "missing"
    return {
        "gate1_schema": "pass" if g1_ok else "fail",
        "gate2_parity": "pass" if g2_ok else "fail",
        "gate2_detail": g2_detail,
        "gate3_memory": "pass" if g3_ok else "fail",
        "gate3_detail": g3_detail,
        "gate4_perf": "pass" if g4_ok else "fail",
        "gate4_detail": g4_detail,
        "gate5_roofline": g5_status,
        "all_passed": bool(g1_ok and g2_ok and g3_ok and g4_ok and g5_ok),
    }


def _extract_parity_cost_summary(receipt: dict[str, Any]) -> dict[str, Any]:
    rf = (receipt.get("metrics") or {}).get("roofline") or {}
    ef = rf.get("empirical_floors") if isinstance(rf, dict) else {}
    pts = ef.get("batch_points") if isinstance(ef, dict) else []
    if not isinstance(pts, list):
        pts = []
    first = pts[0] if pts and isinstance(pts[0], dict) else {}
    return {
        "present": len(pts) > 0,
        "batch_points_count": len(pts),
        "status": rf.get("status") if isinstance(rf, dict) else None,
        "dram_efficiency_pct": rf.get("dram_efficiency_pct") if isinstance(rf, dict) else None,
        "parity_tax_pct": rf.get("parity_tax_pct") if isinstance(rf, dict) else None,
        "wire_precision_tax_pct": rf.get("wire_precision_tax_pct") if isinstance(rf, dict) else None,
        "ref_batch": first.get("batch"),
        "t_mem_copy_us": first.get("t_mem_copy_us"),
        "t_relaxed_us": first.get("t_relaxed_us"),
        "t_exact_us": first.get("t_exact_us"),
        "exact_bf16_pct": first.get("exact_bf16_pct"),
        "max_abs_diff": first.get("max_abs_diff"),
    }


def _extract_receipt_summary(receipt: dict[str, Any], source_path: str | None = None) -> dict[str, Any]:
    topo = receipt.get("topology") or {}
    model = topo.get("model") or {}
    rig = receipt.get("rig") or {}
    cfg = receipt.get("config") or {}
    c1 = _extract_c1_tok_s(receipt)
    c_star, c_star_n = _extract_c_star(receipt)
    coord_gib, mac_gib = _extract_memory_footprint(receipt)
    sim = is_simulated_receipt(receipt)
    sim_badge = None
    if isinstance(rig.get("simulated"), dict):
        sim_badge = rig["simulated"].get("badge") or f"SIM {rig['simulated'].get('target', '')}".strip()
    elif sim:
        sim_badge = "SIM"
    return {
        "id": str(receipt.get("id") or "unknown"),
        "title": str(receipt.get("title") or ""),
        "source_path": source_path,
        "model_name": str(model.get("name") or model.get("id") or "Unknown Model"),
        "model_key": _receipt_model_key(receipt),
        "rig_name": str(rig.get("short_name") or rig.get("name") or rig.get("id") or "Unknown Rig"),
        "rig_id": str(rig.get("id") or ""),
        "rig_key": _receipt_rig_key(receipt),
        "simulated": sim,
        "sim_badge": sim_badge,
        "split_label": str(cfg.get("split_label") or (topo.get("placement") or {}).get("spec") or ""),
        "c1_tok_s": round(c1, 2) if c1 is not None else None,
        "c_star_tok_s": round(c_star, 2) if c_star is not None else None,
        "c_star_concurrency": c_star_n,
        "coord_vram_gib": coord_gib,
        "mac_unified_gib": mac_gib,
        "gates": _evaluate_gates_1_to_5(receipt),
        "parity_cost": _extract_parity_cost_summary(receipt),
    }


def load_existing_receipts(receipts_dirs: Sequence[Path]) -> list[tuple[Path, dict[str, Any]]]:
    found: list[tuple[Path, dict[str, Any]]] = []
    seen: set[Path] = set()
    for d in receipts_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.json")):
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            try:
                obj = load_receipt(p.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError, RecursionError, OverflowError) as exc:
                raise ValueError(f"Invalid comparison evidence in {p}") from exc
            if isinstance(obj, dict) and obj.get("schema") == BENCHMARK_SCHEMA:
                found.append((p, obj))
    return found


def _delta_pair(new_val: float | None, old_val: float | None) -> tuple[float | None, float | None]:
    if new_val is None or old_val is None:
        return None, None
    diff = round(new_val - old_val, 2)
    pct = round(((new_val - old_val) / old_val) * 100.0, 2) if old_val != 0 else None
    return diff, pct


def compare_receipt_against_existing(
    candidate: dict[str, Any],
    existing_receipts: Sequence[tuple[str | None, dict[str, Any]]],
    *,
    candidate_path: str | None = None,
) -> dict[str, Any]:
    cand_sum = _extract_receipt_summary(candidate, source_path=candidate_path)
    cand_m = cand_sum["model_key"]
    cand_r = cand_sum["rig_key"]
    real_matches: list[dict[str, Any]] = []
    sim_matches: list[dict[str, Any]] = []
    for expath, ex_obj in existing_receipts:
        ex_sum = _extract_receipt_summary(ex_obj, source_path=expath)
        if ex_sum["model_key"] != cand_m or ex_sum["rig_key"] != cand_r:
            continue
        if ex_sum["simulated"]:
            sim_matches.append(ex_sum)
        else:
            real_matches.append(ex_sum)
    baseline: dict[str, Any] | None = None
    if real_matches:
        real_matches.sort(key=lambda r: (r["c1_tok_s"] or -1.0, r["c_star_tok_s"] or -1.0), reverse=True)
        baseline = real_matches[0]
    elif sim_matches:
        sim_matches.sort(key=lambda r: (r["c1_tok_s"] or -1.0, r["c_star_tok_s"] or -1.0), reverse=True)
        baseline = sim_matches[0]
    if baseline is None:
        classification = "NEW_CELL"
        badge = "NEW CELL"
    elif baseline["simulated"] and not cand_sum["simulated"]:
        classification = "REPLACES_SIM"
        badge = "REAL HARDWARE"
    elif (
        not cand_sum["simulated"]
        and not baseline["simulated"]
        and (
            (
                cand_sum["c1_tok_s"] is not None
                and baseline["c1_tok_s"] is not None
                and cand_sum["c1_tok_s"] > baseline["c1_tok_s"]
            )
            or (
                cand_sum["c1_tok_s"] == baseline["c1_tok_s"]
                and cand_sum["c_star_tok_s"] is not None
                and baseline["c_star_tok_s"] is not None
                and cand_sum["c_star_tok_s"] > baseline["c_star_tok_s"]
            )
        )
    ):
        classification = "BEATS_CHAMPION"
        badge = "BEATS CHAMPION"
    else:
        classification = "UPDATE"
        badge = "UPDATE"
    c1_diff, c1_pct = _delta_pair(cand_sum["c1_tok_s"], baseline["c1_tok_s"] if baseline else None)
    cs_diff, cs_pct = _delta_pair(cand_sum["c_star_tok_s"], baseline["c_star_tok_s"] if baseline else None)
    vram_diff, _ = _delta_pair(cand_sum["coord_vram_gib"], baseline["coord_vram_gib"] if baseline else None)
    mac_diff, _ = _delta_pair(cand_sum["mac_unified_gib"], baseline["mac_unified_gib"] if baseline else None)
    return {
        "classification": classification,
        "badge": badge,
        "candidate": cand_sum,
        "baseline": baseline,
        "deltas": {
            "c1_tok_s": c1_diff,
            "c1_pct": c1_pct,
            "c_star_tok_s": cs_diff,
            "c_star_pct": cs_pct,
            "coord_vram_gib": vram_diff,
            "mac_unified_gib": mac_diff,
        },
    }

STICKY_COMMENT_MARKER = "<!-- hybridafd-receipt-diff -->"


def _fmt_num(val: float | None, unit: str = "", signed: bool = False) -> str:
    if val is None:
        return "—"
    if signed:
        return f"{val:+.2f}{unit}"
    return f"{val:.2f}{unit}"


def _fmt_delta(diff: float | None, pct: float | None, unit: str = "") -> str:
    if diff is None:
        return "—"
    if pct is not None:
        return f"{diff:+.2f}{unit} ({pct:+.1f}%)"
    return f"{diff:+.2f}{unit}"


def _gate_badge(label: str, state: str) -> str:
    s = str(state or "missing").lower()
    if s == "pass":
        return f"`{label}: PASS`"
    if s == "warn":
        return f"`{label}: WARN`"
    if s == "fail":
        return f"`{label}: FAIL`"
    return f"`{label}: MISSING`"


def load_git_base_receipts(repo_root: Path, base_ref: str, receipts_rel_dir: str = "benchmarks/receipts") -> list[tuple[str | None, dict[str, Any]]]:
    """Load baseline receipts from a git ref (`git ls-tree` + `git show`) for in-place PR diffs.

    Fails closed (raises RuntimeError) on invalid base_ref or git read failure, and accepts
    historical benchmark schemas (`v1`/`v2`) so cross-version anti-restamp pairing always works.
    """
    proc = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", base_ref, receipts_rel_dir],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"git ls-tree failed for base_ref={base_ref!r}: {err_msg}")
    out: list[tuple[str | None, dict[str, Any]]] = []
    for rel in sorted(line.strip() for line in proc.stdout.splitlines() if line.strip().endswith(".json")):
        show = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if show.returncode != 0:
            err_msg = (show.stderr or show.stdout or "").strip() or f"exit code {show.returncode}"
            raise RuntimeError(f"git show failed for {base_ref}:{rel}: {err_msg}")
        try:
            obj = load_receipt(show.stdout)
        except (ValueError, TypeError, RecursionError, OverflowError) as exc:
            raise RuntimeError(f"Invalid base evidence in {base_ref}:{rel}") from exc
        schema_val = obj.get("schema") if isinstance(obj, dict) else None
        if isinstance(obj, dict) and (
            schema_val in HISTORICAL_BENCHMARK_SCHEMAS
            or (isinstance(schema_val, str) and schema_val.startswith("hybridafd.benchmark.v"))
        ):
            out.append((f"{base_ref}:{rel}", obj))
    return out


def _extract_receipt_fingerprint(obj: dict[str, Any]) -> str | None:
    return extract_receipt_fingerprint(obj)


def _extract_reverified_kfp(obj: dict[str, Any]) -> str | None:
    """Return kernel fingerprint from parity_reverified_at_kernel_fingerprint only when valid smoke evidence is present."""
    fp, _ = extract_reverified_fingerprint(obj)
    return fp


def _clean_fp_val(val: Any) -> str | None:
    return val.strip() if isinstance(val, str) and val.strip() else None


def _strict_fp_pair_matches(a: str | None, b: str | None) -> bool:
    """Return True iff two hex fingerprint strings are equal or canonical 16-hex short vs 64-hex full."""
    if not a or not b:
        return False
    sa, sb = a.strip().lower(), b.strip().lower()
    if not re.fullmatch(r"[0-9a-f]+", sa) or not re.fullmatch(r"[0-9a-f]+", sb):
        return False
    if sa == sb:
        return True
    if len(sa) == 64 and len(sb) == 16 and sa[:16] == sb:
        return True
    if len(sb) == 64 and len(sa) == 16 and sb[:16] == sa:
        return True
    return False


def check_fingerprint_restamp(
    candidate: dict[str, Any],
    base: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Detect fingerprint re-stamps where kernel/numerics/performance fingerprint was added, removed, or modified without re-measuring."""
    if not isinstance(base, dict):
        return None
    candidate, base = unpack(candidate), unpack(base)
    cand_fp = _extract_receipt_fingerprint(candidate)
    base_fp = _extract_receipt_fingerprint(base)
    cand_num = extract_receipt_numerics_fingerprint(candidate)
    base_num = extract_receipt_numerics_fingerprint(base)
    cand_perf = extract_receipt_performance_fingerprint(candidate)
    base_perf = extract_receipt_performance_fingerprint(base)

    cand_prov = candidate.get("provenance") if isinstance(candidate.get("provenance"), dict) else {}
    base_prov = base.get("provenance") if isinstance(base.get("provenance"), dict) else {}
    cand_cfg = candidate.get("config") if isinstance(candidate.get("config"), dict) else {}
    base_cfg = base.get("config") if isinstance(base.get("config"), dict) else {}

    changed_fields: list[str] = []
    for key in ("kernel_fingerprint", "numerics_fingerprint", "performance_fingerprint"):
        if (
            _clean_fp_val(candidate.get(key)) != _clean_fp_val(base.get(key))
            or _clean_fp_val(cand_prov.get(key)) != _clean_fp_val(base_prov.get(key))
            or _clean_fp_val(cand_cfg.get(key)) != _clean_fp_val(base_cfg.get(key))
        ):
            changed_fields.append(key)

    if not changed_fields:
        return None

    # Valid structured parity-reverified evidence stamp explicitly authorizes keeping prior measurements
    # ONLY when updating the combined kernel_fingerprint itself (never for backfilling/editing split stamps).
    rev_fp = _extract_reverified_kfp(candidate)
    if (
        changed_fields == ["kernel_fingerprint"]
        and rev_fp
        and cand_fp
        and cand_fp != base_fp
        and _strict_fp_pair_matches(rev_fp, cand_fp)
    ):
        return None
    cand_mt = candidate.get("metrics") or {}
    base_mt = base.get("metrics") or {}
    # Flag restamp if ANY non-empty section OR carried-over secondary metric subfield present in both old and new receipts is byte-identical.
    section_keys = (
        "c1",
        "concurrency",
        "breakdown",
        "context",
        "long_context",
        "telemetry",
        "concurrency_stats",
        "context_128k_cold",
    )
    identical_sections: list[str] = []
    for k in section_keys:
        cv = cand_mt.get(k)
        bv = base_mt.get(k)
        if not cv or not bv:
            continue
        if cv == bv:
            identical_sections.append(k)

    # Also detect carried-over measurement/version-bearing parity summary or copy-rewrite SHA when fingerprints changed
    _PARITY_SUMMARY_MEASURED_TOKENS = ("tok/s", "v0.", "sha=", "dspark=", "mtp=", "copy-rewrite", "swap", "delta", "8/8", "9/9", "10/10")
    cand_opt = cand_mt.get("opt_in_drafter") if isinstance(cand_mt.get("opt_in_drafter"), dict) else {}
    base_opt = base_mt.get("opt_in_drafter") if isinstance(base_mt.get("opt_in_drafter"), dict) else {}
    for par_prefix, cand_par, base_par in (
        ("parity", cand_mt.get("parity"), base_mt.get("parity")),
        ("parity", candidate.get("parity"), base.get("parity")),
        ("opt_in_drafter.parity", cand_opt.get("parity"), base_opt.get("parity")),
    ):
        if not isinstance(cand_par, dict) or not isinstance(base_par, dict):
            continue
        csum = cand_par.get("summary")
        if (
            isinstance(csum, str)
            and csum
            and csum == base_par.get("summary")
            and any(tok in csum.lower() for tok in _PARITY_SUMMARY_MEASURED_TOKENS)
        ):
            if f"{par_prefix}.summary" not in identical_sections:
                identical_sections.append(f"{par_prefix}.summary")
        for sha_k in ("copy_rewrite_sha256_16", "copy_rewrite_sha256"):
            if cand_par.get(sha_k) and cand_par.get(sha_k) == base_par.get(sha_k):
                if f"{par_prefix}.{sha_k}" not in identical_sections:
                    identical_sections.append(f"{par_prefix}.{sha_k}")

    # Subfield-level carried-metric detection (catches partial .update() merges across releases)
    cand_c1 = cand_mt.get("c1") if isinstance(cand_mt.get("c1"), dict) else {}
    base_c1 = base_mt.get("c1") if isinstance(base_mt.get("c1"), dict) else {}
    for subk in (
        "copy_rewrite_verification",
        "copy_rewrite_tok_s",
        "copy_rewrite_sha256_16",
        "copy_rewrite_sha256",
        "draft_stats",
        "json_tok_s",
        "short_256_tok_s",
        "undrafted_short_256_tok_s",
    ):
        if subk in cand_c1 and subk in base_c1 and cand_c1[subk] is not None and cand_c1[subk] == base_c1[subk]:
            identical_sections.append(f"c1.{subk}")

    cand_opt_c1 = cand_opt.get("c1") if isinstance(cand_opt.get("c1"), dict) else {}
    base_opt_c1 = base_opt.get("c1") if isinstance(base_opt.get("c1"), dict) else {}
    for subk in ("copy_rewrite_tok_s", "copy_rewrite_sha256", "copy_rewrite_sha256_16", "json_tok_s", "short_256_tok_s"):
        if subk in cand_opt_c1 and subk in base_opt_c1 and cand_opt_c1[subk] is not None and cand_opt_c1[subk] == base_opt_c1[subk]:
            identical_sections.append(f"opt_in_drafter.c1.{subk}")
    if cand_opt.get("draft_stats") and cand_opt.get("draft_stats") == base_opt.get("draft_stats"):
        identical_sections.append("opt_in_drafter.draft_stats")

    # Carried-over C=1 host RSS subfield (present on legacy v0.2.x DeepSeek receipts, not re-captured on v0.3.0)
    cand_mem = cand_mt.get("memory") if isinstance(cand_mt.get("memory"), dict) else {}
    base_mem = base_mt.get("memory") if isinstance(base_mt.get("memory"), dict) else {}
    if (
        cand_mem.get("host_rss_c1_gib") is not None
        and base_mem.get("host_rss_c1_gib") is not None
        and cand_mem["host_rss_c1_gib"] == base_mem["host_rss_c1_gib"]
    ):
        identical_sections.append("memory.host_rss_c1_gib")

    for ctx_prefix, c_ctx, b_ctx in (
        ("context", cand_mt.get("context"), base_mt.get("context")),
        ("opt_in_drafter.context", cand_opt.get("context"), base_opt.get("context")),
    ):
        if isinstance(c_ctx, dict) and isinstance(b_ctx, dict):
            carried_dec: list[str] = []
            present_dec = 0
            for tier_k, tv in c_ctx.items():
                btv = b_ctx.get(tier_k)
                if not isinstance(tv, dict) or not isinstance(btv, dict):
                    continue
                for fk in ("cold_decode_tok_s", "warm_decode_tok_s"):
                    cv_f = tv.get(fk)
                    bv_f = btv.get(fk)
                    if isinstance(cv_f, (int, float)) and not isinstance(cv_f, bool):
                        present_dec += 1
                        if isinstance(bv_f, (int, float)) and not isinstance(bv_f, bool) and cv_f == bv_f:
                            carried_dec.append(f"{ctx_prefix}.{tier_k}.{fk}")
            if len(carried_dec) >= 2:
                identical_sections.extend(carried_dec)
    if identical_sections:
        fields_lbl = ", ".join(changed_fields)
        return {
            "id": str(candidate.get("id") or "unknown"),
            "changed_fields": changed_fields,
            "base_fingerprint": base_fp,
            "candidate_fingerprint": cand_fp,
            "base_numerics_fingerprint": base_num,
            "candidate_numerics_fingerprint": cand_num,
            "base_performance_fingerprint": base_perf,
            "candidate_performance_fingerprint": cand_perf,
            "identical_sections": identical_sections,
            "reason": (
                f"fingerprint field(s) ({fields_lbl}) added/removed/modified while present metric section(s) "
                f"{', '.join(identical_sections)} are byte-identical without valid "
                f"parity_reverified_at_kernel_fingerprint evidence (re-stamp without full re-measurement)."
            ),
        }
    return None


def find_stale_affected_receipts(
    changed_files: Sequence[str],
    repo_root: Path,
    *,
    base_ref: str | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Identify v2 receipts whose kernel_fingerprint is stale given changed kernel/tuning files."""
    if not changed_files:
        return None, []
    cat_path = repo_root / "models" / "catalog.json"
    if not cat_path.is_file():
        return None, []
    try:
        cat_data = load_catalog_data(catalog_path=cat_path, repo_root=repo_root)
    except Exception:
        return None, []
    if not isinstance(cat_data.get("kernel_deps"), dict):
        return None, []

    affected = compute_affected(
        changed_files,
        repo_root=repo_root,
        catalog_data=cat_data,
        base_ref=str(base_ref or ""),
    )
    if not affected["affected_quants"]:
        return affected, []

    stale: list[dict[str, Any]] = []
    valid_schemas = {BENCHMARK_SCHEMA, "hybridafd.standalone_baseline.v1"}
    all_affected_items = list(affected.get("affected_receipts") or []) + list(affected.get("affected_baselines") or [])
    for item in all_affected_items:
        rel = item["path"]
        quant = item["quant"]
        rp = repo_root / rel
        if not rp.is_file():
            continue
        try:
            obj = load_receipt(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, RecursionError, OverflowError) as exc:
            raise ValueError(f"Invalid receipt evidence in {rp}") from exc
        if not isinstance(obj, dict) or obj.get("schema") not in valid_schemas:
            continue
        ver = verify_receipt_fingerprint(
            obj,
            repo_root=repo_root,
            catalog_data=cat_data,
            filename=rp.name,
            receipt_rel=rel,
        )
        if not ver["ok"]:
            stale.append(
                {
                    "path": rel,
                    "id": str(obj.get("id") or rp.stem),
                    "quant": quant,
                    "chips": ver.get("chips") or [],
                    "status": ver.get("status") or "stale",
                    "drift_class": ver.get("drift_class") or "unknown",
                    "change_class": item.get("change_class") or affected.get("change_class"),
                    "requires_recert": bool(ver.get("requires_recert", True)),
                    "requires_golden_and_anchor_check": bool(ver.get("requires_golden_and_anchor_check", False)),
                    "recorded_fingerprint": ver.get("recorded_fingerprint") or "(missing)",
                    "current_fingerprint": ver.get("expected_short_fingerprint") or "",
                    "reasons": affected["reasons"].get(quant, []),
                    "rerun_cmd": f"./hybridafd tune --quant {quant} --json && python3 bench/validate_receipts.py {rel}",
                }
            )
    return affected, stale


def render_comparisons_markdown(
    comparisons: Sequence[dict[str, Any]],
    *,
    stale_receipts: Sequence[dict[str, Any]] | None = None,
    affected_scope: dict[str, Any] | None = None,
) -> str:
    """Render receipt comparisons and optional stale kernel receipt diagnostics into sticky-comment Markdown."""
    lines = [
        STICKY_COMMENT_MARKER,
        "## HybridAFD Benchmark Receipt Diff",
        "",
    ]
    if not comparisons and not stale_receipts:
        lines.append(f"_No `{BENCHMARK_SCHEMA}` receipts or stale kernel receipts detected in this diff._")
        return "\n".join(lines) + "\n"

    for idx, cmp in enumerate(comparisons):
        if idx > 0:
            lines.append("---")
            lines.append("")
        cls = cmp["classification"]
        badge = cmp["badge"]
        cand = cmp["candidate"]
        base = cmp["baseline"]
        d = cmp["deltas"]
        gates = cand["gates"]
        pc = cand["parity_cost"]

        promo_note = ""
        if cls == "REPLACES_SIM":
            promo_note = " — **real-hardware anchor receipt**"
        elif cls == "BEATS_CHAMPION":
            promo_note = " — **New champion**"
        elif cls == "NEW_CELL":
            promo_note = " — **New `(model, rig)` cell**"

        lines.append(f"### `{badge}` · {cand['model_name']} on {cand['rig_name']}{promo_note}")
        lines.append("")
        meta_bits = [f"**Receipt:** `{cand['id']}`"]
        if cand.get("split_label"):
            meta_bits.append(f"**Split:** `{cand['split_label']}`")
        if base:
            base_tag = f" ({base['sim_badge']})" if base.get("simulated") and base.get("sim_badge") else ""
            meta_bits.append(f"**Baseline:** `{base['id']}`{base_tag}")
        else:
            meta_bits.append("**Baseline:** _none (new cell)_")
        lines.append(" · ".join(meta_bits))
        lines.append("")

        c_star_label = (
            f"C* (C={cand['c_star_concurrency']}) tok/s"
            if cand.get("c_star_concurrency")
            else "C* agg tok/s"
        )
        lines.extend(
            [
                "| Metric | Baseline | Candidate | Delta |",
                "|---|---:|---:|---:|",
                f"| **C=1 decode tok/s** | {_fmt_num(base['c1_tok_s'] if base else None)} | {_fmt_num(cand['c1_tok_s'])} | {_fmt_delta(d['c1_tok_s'], d['c1_pct'])} |",
                f"| **{c_star_label}** | {_fmt_num(base['c_star_tok_s'] if base else None)} | {_fmt_num(cand['c_star_tok_s'])} | {_fmt_delta(d['c_star_tok_s'], d['c_star_pct'])} |",
                f"| **Coord VRAM (GiB)** | {_fmt_num(base['coord_vram_gib'] if base else None, ' GiB')} | {_fmt_num(cand['coord_vram_gib'], ' GiB')} | {_fmt_num(d['coord_vram_gib'], ' GiB', signed=True)} |",
                f"| **Mac Unified (GiB)** | {_fmt_num(base['mac_unified_gib'] if base else None, ' GiB')} | {_fmt_num(cand['mac_unified_gib'], ' GiB')} | {_fmt_num(d['mac_unified_gib'], ' GiB', signed=True)} |",
                "",
            ]
        )

        gate_line = " · ".join(
            [
                _gate_badge("Schema", gates["gate1_schema"]),
                _gate_badge("Parity", gates["gate2_parity"]),
                _gate_badge("Memory", gates["gate3_memory"]),
                _gate_badge("Perf", gates["gate4_perf"]),
                _gate_badge("Roofline", gates["gate5_roofline"]),
            ]
        )
        lines.append(f"**Verification Gates:** {gate_line}")
        lines.append("")

        if pc.get("present"):
            parts = [f"batch points: `{pc['batch_points_count']}`"]
            if pc.get("dram_efficiency_pct") is not None:
                parts.append(f"DRAM eff: `{pc['dram_efficiency_pct']:.1f}%`")
            if pc.get("parity_tax_pct") is not None:
                parts.append(f"parity tax: `{pc['parity_tax_pct']:.2f}%`")
            if pc.get("wire_precision_tax_pct") is not None:
                parts.append(f"wire tax: `{pc['wire_precision_tax_pct']:.1f}%`")
            if pc.get("t_mem_copy_us") is not None and pc.get("t_relaxed_us") is not None and pc.get("t_exact_us") is not None:
                parts.append(
                    f"B={pc.get('ref_batch', 1)} (`T_mem={pc['t_mem_copy_us']}us`, `T_rel={pc['t_relaxed_us']}us`, `T_ex={pc['t_exact_us']}us`)"
                )
            lines.append("**`--bench-parity-cost`:** " + " · ".join(parts))
            lines.append("")
        else:
            lines.append("**`--bench-parity-cost`:** _not attached_")
            lines.append("")

    if stale_receipts:
        if comparisons:
            lines.append("---")
            lines.append("")
        quants_str = ", ".join(f"`{q}`" for q in (affected_scope or {}).get("affected_quants") or [])
        lines.append("### Stale Affected Receipts (Kernel / Tuning Change Detected)")
        lines.append("")
        if quants_str:
            lines.append(f"Affected quant families: {quants_str}. Refresh these receipts (or apply PR label `receipt-refresh-deferred` to defer):")
            lines.append("")
        lines.append("| Receipt | Quant | Recorded Fingerprint | Current Fingerprint | Re-Run Command |")
        lines.append("|---|---|---|---|---|")
        for st in stale_receipts:
            lines.append(
                f"| `{st['path']}` | `{st['quant']}` | `{st['recorded_fingerprint']}` | "
                f"`{st['current_fingerprint']}` | `{st['rerun_cmd']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def compare_receipt_files(
    receipt_paths: Sequence[Path],
    *,
    existing_dirs: Sequence[Path] | None = None,
    base_ref: str | None = None,
    changed_files: Sequence[str] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Compare one or more receipt files against existing/baseline receipts and detect stale kernel receipts."""
    root = (repo_root or REPO_ROOT).resolve()
    dirs = list(existing_dirs) if existing_dirs is not None else [root / "benchmarks" / "receipts"]

    existing_base: list[tuple[str | None, dict[str, Any]]] = []
    comparisons: list[dict[str, Any]] = []
    restamp_violations: list[dict[str, Any]] = []
    errors: list[str] = []
    if base_ref:
        try:
            existing_base.extend(load_git_base_receipts(root, base_ref))
        except RuntimeError as exc:
            errors.append(str(exc))

    cand_resolved = {p.resolve() for p in receipt_paths if p.exists()}
    if not base_ref and not existing_base:
        try:
            for ep, eobj in load_existing_receipts(dirs):
                if ep.resolve() not in cand_resolved:
                    existing_base.append((str(ep), eobj))
        except ValueError as exc:
            errors.append(str(exc))
    base_by_id = {str(bobj.get("id") or ""): bobj for _, bobj in existing_base if isinstance(bobj, dict)}
    base_by_name = {
        Path(str(bpath).split(":", 1)[-1]).name: bobj
        for bpath, bobj in existing_base
        if bpath and isinstance(bobj, dict)
    }
    for rp in receipt_paths:
        if not rp.is_file():
            errors.append(f"{rp}: file not found")
            continue
        try:
            obj = load_receipt(rp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rp}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict) or obj.get("schema") != BENCHMARK_SCHEMA:
            continue
        base_match = base_by_name.get(rp.name) or base_by_id.get(str(obj.get("id") or ""))
        restamp = check_fingerprint_restamp(obj, base_match)
        if restamp is not None:
            restamp["path"] = str(rp)
            restamp_violations.append(restamp)
            errors.append(f"{rp}: fingerprint_integrity failed — {restamp['reason']}")
        comparisons.append(
            compare_receipt_against_existing(
                obj,
                existing_base,
                candidate_path=str(rp),
            )
        )

    all_changed = list(changed_files or [])
    if not all_changed and base_ref:
        proc = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{base_ref}...HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            all_changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]

    try:
        affected_scope, stale_receipts = find_stale_affected_receipts(all_changed, root, base_ref=base_ref)
    except ValueError as exc:
        errors.append(str(exc))
        affected_scope, stale_receipts = None, []
    markdown = render_comparisons_markdown(
        comparisons,
        stale_receipts=stale_receipts,
        affected_scope=affected_scope,
    )
    return {
        "ok": len(errors) == 0,
        "count": len(comparisons),
        "stale_count": len(stale_receipts),
        "restamp_violations": restamp_violations,
        "comparisons": comparisons,
        "stale_receipts": stale_receipts,
        "affected_scope": affected_scope,
        "errors": errors,
        "markdown": markdown,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tools/pr_receipt_diff.py",
        description="Compare new/updated HybridAFD benchmark receipts and report stale kernel receipts.",
    )
    ap.add_argument("receipts", nargs="*", help="Receipt JSON file(s) to compare")
    ap.add_argument(
        "--existing-dir",
        action="append",
        default=None,
        help="Directory containing existing receipts (default: benchmarks/receipts)",
    )
    ap.add_argument(
        "--base-ref",
        default=None,
        help="Optional git ref (e.g. origin/main) to load baseline receipts and changed files from git history",
    )
    ap.add_argument(
        "--changed-files",
        nargs="+",
        action="extend",
        default=None,
        help="Optional list of changed repo files for kernel/tuning staleness detection",
    )
    ap.add_argument("--repo-root", default=None, help="Override repository root directory")
    ap.add_argument("--markdown-out", default=None, help="Optional file path to write rendered Markdown")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT

    receipt_paths: list[Path] = []
    for raw in args.receipts:
        p = Path(raw)
        if not p.is_absolute():
            p = root / p
        receipt_paths.append(p)

    # If no explicit receipt paths provided and --base-ref given, discover changed receipts from git diff
    if not receipt_paths and args.base_ref:
        proc = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{args.base_ref}...HEAD", "--", "benchmarks/receipts"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                rel = line.strip()
                if rel.endswith(".json") and (root / rel).is_file():
                    receipt_paths.append(root / rel)

    existing_dirs = [Path(d) if Path(d).is_absolute() else root / d for d in args.existing_dir] if args.existing_dir else None
    res = compare_receipt_files(
        receipt_paths,
        existing_dirs=existing_dirs,
        base_ref=args.base_ref,
        changed_files=args.changed_files,
        repo_root=root,
    )
    if args.markdown_out:
        out_p = Path(args.markdown_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(res["markdown"], encoding="utf-8")

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(res["markdown"], end="")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
