#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier 0 fail-closed CI verifier for HybridAFD benchmark receipts & standalone baselines.

Pure Python 3.9+ stdlib validator run by GitHub Actions and `tools/preflight.py`.
Validates both hybrid (`hybridafd.benchmark.v1`) and standalone (`hybridafd.standalone_baseline.v1`)
receipts through one shared fail-closed pipeline:
  1. Schema structure, provenance (`timestamp_utc`, `kernel_fingerprint`, floor/engine metadata)
  2. Zero-swap (`swap_mb == 0`), zero Metal reserve overflows, zero mid-pass growth
  3. Non-waivable simulated hardware cap enforcement + explicit SIM host real-BW upper bound
  4. Explicit thinking mode (`thinking_mode`: 'on' | 'off' | 'budget:<N>' | bool)
  5. Required `metrics.breakdown` and `step_anatomy` with arithmetic checks (never silent-skip)
  6. Unified context accessor across `metrics.context{}` and `metrics.long_context[]`
  7. `drafter_net` across legacy (`drafter_on_tok_s`/`drafter_off_tok_s`) and Qwen4/standalone
     (`pooled_tok_s`/`undrafted_pooled_tok_s` + `opt_in_drafter`) fields
  8. Exact parity integrity (`parity.status == "exact"`, recursive scan, SHA cross-check)
  9. Strict numeric expiring waivers (numeric `max_gap_ratio <= 2.0`, expiry <= 30d, unexpired,
     performance waivers strictly disallowed on anchor receipts)
 10. Privacy & leak scrub (no RFC1918 LAN IPs, `.lan` hostnames, or local home paths)

Exit codes:
  0 — All receipts passed (0 hard fails, 0 soft warnings)
  1 — One or more hard failures detected
  2 — Zero hard failures, one or more soft warnings detected (blocks preflight on anchors)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from cli.receipt_evidence import unpack  # noqa: E402
from cli.schemas import BENCHMARK_SCHEMA, STANDALONE_BASELINE_SCHEMA  # noqa: E402
from tools.affected_benchmarks import (  # noqa: E402
    check_receipt_fingerprint_consistency,
    verify_receipt_fingerprint,
)

NON_WAIVABLE_CHECKS = frozenset({
    "simulated_cap_gib",
    "sim_host_bw_upper_bound",
    "thinking_mode",
    "swap_mb",
    "reserve_overflows",
    "parity_integrity",
    "privacy_hygiene",
    "schema",
    "provenance",
    "breakdown",
    "step_anatomy",
    "context_policy",
    "floor_provenance",
    "tuning_binding",
    "waiver_policy",
    "waiver_evidence",
    "anchor_registry_mismatch",
    "anchor_registry_missing",
    "kernel_fingerprint",
    "numerics_fingerprint",
    "kernel_fingerprint_perf_drift",
    "fidelity",
})

PERFORMANCE_WAIVER_CHECKS = frozenset({
    "dram_efficiency_pct",
    "live_dram_eff",
    "parity_tax_pct",
    "host_wire_slack",
    "rpc_wire_ratio",
    "wire_coalescing_ratio",
    "worker_host_us",
    "hop_latency",
    "dvfs_droop_ratio",
    "regression_pct",
    "concurrency_scaling",
    "prefill_roofline",
    "prefill_wire",
    "drafter_net",
    "coord_unused_gib",
    "per_gpu_vram",
    "prefill_utilization",
    "decode_utilization",
    "external_ratio",
    "gate5_roofline",
})

KNOWN_WAIVER_CHECKS = PERFORMANCE_WAIVER_CHECKS

HARD_DVFS_DROOP_MAX = 1.35
HARD_WIRE_COALESCE_MAX = 2.5
WORKER_INVESTIGATE_US = 180.0
WORKER_ADVISORY_US = 110.0
HARD_LIVE_DRAM_EFF_MIN_PCT = 30.0
SOFT_DRAM_EFF_MIN_PCT = 50.0
HARD_TIER1_DECODE_UTIL_MIN_PCT = 40.0
HARD_TIER1_PREFILL_UTIL_MIN_PCT = 15.0
HARD_TIER4_EXTERNAL_RATIO_MIN = 0.50
HARD_WARM_TTFT_MAX_FRAC = 0.50
HARD_WARM_CACHE_MIN_FRAC = 0.50
HARD_DRAFTER_SLOWDOWN_MAX = 0.95
SOFT_DRAFTER_SLOWDOWN_MAX = 0.99

WAIVER_MAX_GAP_RATIO = 2.0
WAIVER_MAX_EXPIRY_DAYS = 30
MAX_FUTURE_CLOCK_SKEW = timedelta(minutes=5)

_DRAFTER_DISABLED_RX = re.compile(
    r"^(?:none|off|disabled|no\s+drafter|undrafted|false|0)(?:\s*\([^)]*\))?\s*$",
    re.IGNORECASE,
)

PRIVACY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_ip_192", re.compile(r"(?<!\d)192\.168\.\d+\.\d+(?!\d)")),
    ("private_ip_10", re.compile(r"(?<!\d)10\.\d+\.\d+\.\d+(?!\d)")),
    ("private_ip_172", re.compile(r"(?<!\d)172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+(?!\d)")),
    ("lan_hostname", re.compile(r"\b[a-zA-Z0-9_-]+\.lan\b", re.IGNORECASE)),
    ("home_path", re.compile(r"(?:/Users/|/home/|/srv/)")),
]

FIDELITY_COPY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("knapsack_term", re.compile(r"knapsack", re.IGNORECASE)),
    ("disallowed_marketing_slang", re.compile(r"\bbe" + r"ast[\s_-]*mode\b", re.IGNORECASE)),
    ("hype_tier_copy", re.compile(r"\b(?:flagship|halo)\b|\b(?:consumer|pro)[\s_-]+tier\b", re.IGNORECASE)),
    ("lab_repo_name", re.compile(r"HybridAFD" + r"-lab")),
    ("external_engine_ref", re.compile(r"tes" + r"sera", re.IGNORECASE)),
]

FIDELITY_TOP_KEYS = frozenset({"kl", "stage2"})
FIDELITY_KL_KEYS = frozenset({
    "mean_kl", "delta_pct", "top1_agreement_pct", "top1_pct",
    "comparison_kl", "comparison_label", "vocab_size", "tokens_evaluated",
    "reference_label", "method", "is_reference",
})
FIDELITY_STAGE2_KEYS = frozenset({
    "thinking_mode", "reference_label", "suite", "min_holm_p", "verdict",
    "is_reference", "benchmarks",
})
FIDELITY_BENCH_KEYS = frozenset({
    "passed", "n", "pct", "ref_pct", "delta_vs_ref_pp",
    "mcnemar_p", "holm_p", "mcnemar_holm_p",
    "ci95_half_pp", "wilson_ci95_pp", "ci_low", "ci_high", "pass_at_1", "verdict",
})
FIDELITY_VERDICTS = frozenset({
    "non_inferior", "no_sig_degradation", "inconclusive", "degraded", "reference",
})

PARITY_KEY_RX = re.compile(r"(?:^|_)exact(?:_|$)|_parity$|_matched$|_enforced$")
PARITY_RATIO_ALLOWED_RX = re.compile(r"_on_vs_off_exact$")
PARITY_ALLOW_FALSE = frozenset({"matches_tp2_k20_reference"})
MATCHED_RX = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\b")
THINKING_BUDGET_RX = re.compile(r"^budget:[1-9]\d*$")
HEX_FINGERPRINT_RX = re.compile(r"^[0-9a-fA-F]{8,64}$")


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


def _parse_iso_utc(raw: Any) -> datetime | None:
    """Parse an ISO-8601 UTC date (`YYYY-MM-DD`) or timestamp (`...Z` / `+00:00`)."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            return None
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def extract_gate_name(message: str) -> str:
    """Extract canonical gate identifier prefix from a hard_fail or soft_warn message."""
    head = str(message or "").split(":", 1)[0].strip()
    if "(" in head:
        head = head.split("(", 1)[0].strip()
    return head or "unknown"


def extract_context_rows(metrics: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Unified context accessor reading BOTH `metrics.context{}` and `metrics.long_context[]`.

    Returns `(rows, errors)`. Fails closed if neither contains valid context row objects,
    or if either field is present with a malformed container/element type.
    """
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    if not isinstance(metrics, dict):
        return rows, ["context_policy: metrics must be a JSON object"]

    raw_ctx = metrics.get("context")
    if raw_ctx is not None:
        if not isinstance(raw_ctx, dict):
            errors.append(f"context_policy: metrics.context must be an object (got {type(raw_ctx).__name__})")
        else:
            for ck, cv in raw_ctx.items():
                if not isinstance(cv, dict):
                    errors.append(f"context_policy: metrics.context.{ck} must be an object (got {type(cv).__name__})")
                    continue
                rows.append({
                    "label": str(ck),
                    "row": cv,
                    "path": f"metrics.context.{ck}",
                    "source": "context",
                })

    raw_lc = metrics.get("long_context")
    if raw_lc is not None:
        if not isinstance(raw_lc, list):
            errors.append(f"context_policy: metrics.long_context must be a list (got {type(raw_lc).__name__})")
        else:
            for idx, row in enumerate(raw_lc):
                if not isinstance(row, dict):
                    errors.append(f"context_policy: metrics.long_context[{idx}] must be an object (got {type(row).__name__})")
                    continue
                lbl = str(row.get("label") or row.get("actual_tokens_label") or f"row_{idx}")
                rows.append({
                    "label": lbl,
                    "row": row,
                    "path": f"metrics.long_context[{idx}]",
                    "source": "long_context",
                })

    if not rows and not errors:
        errors.append("context_policy: missing required context rows in metrics.context / metrics.long_context")

    return rows, errors


def load_authoritative_anchor_registry(
    repo_root: Path | None,
    *,
    include_lab: bool = True,
) -> tuple[set[str] | None, str | None]:
    """Load the operator-owned top-level `anchor_receipts` registry from `models/catalog.json`.

    Returns `(anchor_paths_set, error_message)`. Fails closed whenever `repo_root` is provided
    and `models/catalog.json` is missing, unreadable, or lacks a valid non-empty `anchor_receipts`
    mapping. When `include_lab=True` (default), also unions optional `lab_anchor_receipts` so
    `lab_only` pre-release anchors (e.g. `0.3.0` models kept in-tree during `0.2.0`) remain
    under full Tier 0 anchor enforcement without weakening any public `anchor_receipts` guard.
    """
    if repo_root is None:
        return None, None
    cat_path = repo_root / "models" / "catalog.json"
    if not cat_path.is_file():
        return None, "models/catalog.json missing"
    try:
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"models/catalog.json unreadable ({exc})"
    if not isinstance(cat, dict):
        return None, "models/catalog.json root must be a JSON object"
    raw = cat.get("anchor_receipts")
    if raw is None:
        return None, "models/catalog.json missing required anchor_receipts registry"

    anchors: set[str] = set()
    if isinstance(raw, dict):
        if not raw:
            return None, "models/catalog.json anchor_receipts registry is empty"
        for fam, paths in raw.items():
            if not isinstance(fam, str) or not fam.strip():
                return None, "models/catalog.json anchor_receipts family key must be a non-empty string"
            if not isinstance(paths, list) or not paths:
                return None, f"models/catalog.json anchor_receipts.{fam} must be a non-empty list"
            for p in paths:
                if not isinstance(p, str) or not p.strip():
                    return None, f"models/catalog.json anchor_receipts.{fam} contains non-string/empty path"
                anchors.add(p.strip().replace("\\", "/").lstrip("./"))
    elif isinstance(raw, list):
        if not raw:
            return None, "models/catalog.json anchor_receipts list is empty"
        for p in raw:
            if not isinstance(p, str) or not p.strip():
                return None, "models/catalog.json anchor_receipts contains non-string/empty path"
            anchors.add(p.strip().replace("\\", "/").lstrip("./"))
    else:
        return None, f"models/catalog.json anchor_receipts must be an object or list (got {type(raw).__name__})"

    if not anchors:
        return None, "models/catalog.json anchor_receipts resolved to zero anchors"

    if include_lab and "lab_anchor_receipts" in cat and cat.get("lab_anchor_receipts") is not None:
        raw_lab = cat.get("lab_anchor_receipts")
        if not isinstance(raw_lab, dict):
            return None, f"models/catalog.json lab_anchor_receipts must be an object (got {type(raw_lab).__name__})"
        for fam, paths in raw_lab.items():
            if not isinstance(fam, str) or not fam.strip():
                return None, "models/catalog.json lab_anchor_receipts family key must be a non-empty string"
            if not isinstance(paths, list) or not paths:
                return None, f"models/catalog.json lab_anchor_receipts.{fam} must be a non-empty list"
            for p in paths:
                if not isinstance(p, str) or not p.strip():
                    return None, f"models/catalog.json lab_anchor_receipts.{fam} contains non-string/empty path"
                anchors.add(p.strip().replace("\\", "/").lstrip("./"))

    return anchors, None


def _relative_to_repo(rp: Path, root: Path) -> str | None:
    """Return POSIX relative path of `rp` under `root`, handling case-insensitive macOS/Windows paths."""
    try:
        return rp.relative_to(root).as_posix()
    except ValueError:
        pass
    if sys.platform in ("darwin", "win32"):
        rp_parts = rp.parts
        root_parts = root.parts
        if len(rp_parts) >= len(root_parts) and all(
            os.path.normcase(a).lower() == os.path.normcase(b).lower()
            for a, b in zip(rp_parts[: len(root_parts)], root_parts)
        ):
            return Path(*rp_parts[len(root_parts) :]).as_posix() if len(rp_parts) > len(root_parts) else "."
    return None


def resolve_anchor_status(
    data: Any,
    *,
    rel_path: str | None = None,
    repo_root: Path | None = None,
) -> tuple[bool, str | None]:
    """Resolve authoritative anchor status and detect self-attested disagreement.

    Precedence (Operator Decision D7):
      1. Authoritative top-level `models/catalog.json["anchor_receipts"]` registry ALWAYS wins
         when validating an in-repo path (`rel_path` inside `repo_root`). A receipt's
         `"anchor": false` can NEVER opt out a registered anchor.
      2. If validating an in-repo path and `models/catalog.json` is missing, unreadable, or lacks
         a valid non-empty `anchor_receipts` mapping, fail closed with `anchor_registry_missing`
         (and treat as `anchor=True`) rather than falling back to receipt self-attestation.
      3. If the receipt's self-attested boolean `"anchor"` disagrees with the authoritative
         registry, return `(authoritative_bool, "anchor_registry_mismatch: ...")` so Tier 0
         hard-fails without weakening anchor enforcement.
      4. Fallback for genuinely out-of-repo or synthetic in-memory receipts without a repo catalog:
         explicit boolean `"anchor"`, else fail-closed `True`.
    """
    if rel_path and repo_root is not None:
        raw_rel = str(rel_path).replace("\\", "/")
        is_abs = raw_rel.startswith("/") or bool(re.match(r"^[A-Za-z]:/", raw_rel))
        norm_rel: str | None = None
        if is_abs:
            norm_rel = _relative_to_repo(Path(rel_path).resolve(), repo_root.resolve())
        else:
            norm_rel = raw_rel.lstrip("./")

        if norm_rel is not None:
            registry, reg_err = load_authoritative_anchor_registry(repo_root)
            if reg_err is not None:
                return True, f"anchor_registry_missing: authoritative anchor registry unavailable ({reg_err})"
            if registry is not None:
                auth_anchor = norm_rel in registry
                if isinstance(data, dict) and isinstance(data.get("anchor"), bool):
                    declared = bool(data["anchor"])
                    if declared != auth_anchor:
                        return (
                            auth_anchor,
                            f"anchor_registry_mismatch: receipt declares anchor={declared!r} but authoritative "
                            f"models/catalog.json anchor_receipts classifies {norm_rel!r} as anchor={auth_anchor!r}",
                        )
                return auth_anchor, None

    if isinstance(data, dict) and isinstance(data.get("anchor"), bool):
        return bool(data["anchor"]), None
    return True, None


def resolve_is_anchor(
    data: Any,
    *,
    rel_path: str | None = None,
    repo_root: Path | None = None,
) -> bool:
    """Resolve whether a receipt or standalone baseline is an anchor (authoritative catalog wins)."""
    is_anchor, _ = resolve_anchor_status(data, rel_path=rel_path, repo_root=repo_root)
    return is_anchor


def _is_simulated_receipt_data(data: dict[str, Any]) -> bool:
    rig = data.get("rig")
    if isinstance(rig, dict):
        sim = rig.get("simulated")
        if (isinstance(sim, bool) and sim) or (isinstance(sim, dict) and len(sim) > 0):
            return True
    topo = data.get("topology")
    if isinstance(topo, dict):
        for node in topo.get("nodes") or []:
            if isinstance(node, dict):
                nsim = node.get("simulated")
                if (isinstance(nsim, bool) and nsim) or (isinstance(nsim, dict) and len(nsim) > 0):
                    return True
    return False


def _scan_parity(obj: Any, path: str, hard_fails: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks, p = str(k), f"{path}.{k}"
            if isinstance(v, (dict, list)):
                _scan_parity(v, p, hard_fails)
            elif ks in PARITY_ALLOW_FALSE:
                continue
            elif PARITY_KEY_RX.search(ks):
                if v is True:
                    continue
                if PARITY_RATIO_ALLOWED_RX.search(ks) and isinstance(v, str):
                    m = MATCHED_RX.match(v)
                    if m and m.group(1) == m.group(2) and int(m.group(2)) > 0:
                        continue
                hard_fails.append(f"parity_integrity: {p} must be True when status=='exact' (got {v!r})")
            elif ks == "matched":
                m = MATCHED_RX.match(str(v)) if isinstance(v, str) else None
                if not m or m.group(1) != m.group(2) or int(m.group(2)) == 0:
                    hard_fails.append(f"parity_integrity: {p} must be 'N/N' with N>0 (got {v!r})")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_parity(v, f"{path}[{i}]", hard_fails)


def _wilson_half_pp(passed: int, n_total: int) -> float:
    if n_total <= 0:
        return 0.0
    z = 1.959963984540054
    p = max(0.0, min(1.0, float(passed) / float(n_total)))
    z2 = z * z
    denom = 1.0 + z2 / float(n_total)
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n_total))) / float(n_total))) / denom
    return half * 100.0


def _scrub_fidelity_text(text: str, path: str, hard_fails: list[str]) -> None:
    for label, rx in PRIVACY_PATTERNS:
        m = rx.search(text)
        if m:
            hard_fails.append(f"privacy_hygiene ({label}): {path} contains forbidden literal {m.group(0)!r}")
    for label, rx in FIDELITY_COPY_PATTERNS:
        m = rx.search(text)
        if m:
            hard_fails.append(f"fidelity: {path} contains disallowed copy ({label}): {m.group(0)!r}")


def _scrub_fidelity_strings(obj: Any, path: str, hard_fails: list[str]) -> None:
    """Apply privacy and public-copy hygiene scrub to all dict keys and string values inside metrics.fidelity."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                _scrub_fidelity_text(k, f"{path}.<key:{k}>", hard_fails)
            _scrub_fidelity_strings(v, f"{path}.{k}", hard_fails)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scrub_fidelity_strings(v, f"{path}[{i}]", hard_fails)
    elif isinstance(obj, str):
        _scrub_fidelity_text(obj, path, hard_fails)


def _validate_fidelity(raw_fidelity: Any, hard_fails: list[str]) -> None:
    """Validate optional metrics.fidelity (sibling to metrics.parity; never touches _scan_parity)."""
    if raw_fidelity is None:
        return
    if not isinstance(raw_fidelity, dict) or not raw_fidelity:
        hard_fails.append(
            f"fidelity: metrics.fidelity must be a non-empty object (got {type(raw_fidelity).__name__})"
        )
        return

    _scrub_fidelity_strings(raw_fidelity, "metrics.fidelity", hard_fails)

    unknown_top = sorted(set(raw_fidelity.keys()) - FIDELITY_TOP_KEYS)
    if unknown_top:
        hard_fails.append(f"fidelity: metrics.fidelity contains unknown keys: {unknown_top}")

    has_kl = "kl" in raw_fidelity and raw_fidelity.get("kl") is not None
    has_stage2 = "stage2" in raw_fidelity and raw_fidelity.get("stage2") is not None
    if not has_kl and not has_stage2:
        hard_fails.append("fidelity: metrics.fidelity must define at least 'kl' or 'stage2'")
        return

    if has_kl:
        kl = raw_fidelity["kl"]
        if not isinstance(kl, dict):
            hard_fails.append(f"fidelity: metrics.fidelity.kl must be an object (got {type(kl).__name__})")
        else:
            unknown_kl = sorted(set(kl.keys()) - FIDELITY_KL_KEYS)
            if unknown_kl:
                hard_fails.append(f"fidelity: metrics.fidelity.kl contains unknown keys: {unknown_kl}")
            mk = _f(kl.get("mean_kl"))
            if mk is None or mk < 0.0 or mk > 50.0:
                hard_fails.append(
                    f"fidelity: metrics.fidelity.kl.mean_kl must be a finite number in [0.0, 50.0] (got {kl.get('mean_kl')!r})"
                )
            dp_val: float | None = None
            if "delta_pct" in kl and kl.get("delta_pct") is not None:
                dp_val = _f(kl.get("delta_pct"))
                if dp_val is None or dp_val < -100.0:
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.kl.delta_pct must be a finite number >= -100.0 (got {kl.get('delta_pct')!r})"
                    )
            for pct_k in ("top1_agreement_pct", "top1_pct"):
                if pct_k in kl and kl.get(pct_k) is not None:
                    pv = _f(kl.get(pct_k))
                    if pv is None or pv < 0.0 or pv > 100.0:
                        hard_fails.append(
                            f"fidelity: metrics.fidelity.kl.{pct_k} must be finite in [0, 100] (got {kl.get(pct_k)!r})"
                        )
            if "comparison_kl" in kl and kl.get("comparison_kl") is not None:
                ck = _f(kl.get("comparison_kl"))
                if ck is None or ck < 0.0 or ck > 50.0:
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.kl.comparison_kl must be finite in [0.0, 50.0] (got {kl.get('comparison_kl')!r})"
                    )
            for int_k in ("vocab_size", "tokens_evaluated"):
                if int_k in kl and kl.get(int_k) is not None:
                    iv = kl.get(int_k)
                    if isinstance(iv, bool) or not isinstance(iv, int) or iv <= 0:
                        hard_fails.append(
                            f"fidelity: metrics.fidelity.kl.{int_k} must be a positive integer (got {iv!r})"
                        )
            for str_k in ("reference_label", "method", "comparison_label"):
                if str_k in kl and kl.get(str_k) is not None:
                    sv = kl.get(str_k)
                    if not isinstance(sv, str) or not sv.strip():
                        hard_fails.append(
                            f"fidelity: metrics.fidelity.kl.{str_k} must be a non-empty string (got {sv!r})"
                        )
            if "is_reference" in kl and kl.get("is_reference") is not None:
                if not isinstance(kl.get("is_reference"), bool):
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.kl.is_reference must be bool (got {kl.get('is_reference')!r})"
                    )
                elif kl.get("is_reference") is True:
                    if mk is not None and mk != 0.0:
                        hard_fails.append(
                            f"fidelity: metrics.fidelity.kl.is_reference=true requires mean_kl == 0.0 (got {mk})"
                        )
                    if dp_val is not None and dp_val != 0.0:
                        hard_fails.append(
                            f"fidelity: metrics.fidelity.kl.is_reference=true requires delta_pct == 0.0 or null (got {dp_val})"
                        )

    if has_stage2:
        st2 = raw_fidelity["stage2"]
        if not isinstance(st2, dict):
            hard_fails.append(f"fidelity: metrics.fidelity.stage2 must be an object (got {type(st2).__name__})")
        else:
            unknown_s2 = sorted(set(st2.keys()) - FIDELITY_STAGE2_KEYS)
            if unknown_s2:
                hard_fails.append(f"fidelity: metrics.fidelity.stage2 contains unknown keys: {unknown_s2}")
            tm = st2.get("thinking_mode")
            if not isinstance(tm, str) or tm not in ("off", "on"):
                hard_fails.append(
                    f"fidelity: metrics.fidelity.stage2.thinking_mode must be 'off' or 'on' (got {tm!r})"
                )
            for str_k in ("reference_label", "suite"):
                if str_k in st2 and st2.get(str_k) is not None:
                    sv = st2.get(str_k)
                    if not isinstance(sv, str) or not sv.strip():
                        hard_fails.append(
                            f"fidelity: metrics.fidelity.stage2.{str_k} must be a non-empty string (got {sv!r})"
                        )
            if "verdict" in st2 and st2.get("verdict") is not None:
                vv = st2.get("verdict")
                if not isinstance(vv, str) or vv not in FIDELITY_VERDICTS:
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.stage2.verdict must be one of {sorted(FIDELITY_VERDICTS)} (got {vv!r})"
                    )
            mhp_declared: float | None = None
            if "min_holm_p" in st2 and st2.get("min_holm_p") is not None:
                mhp_declared = _f(st2.get("min_holm_p"))
                if mhp_declared is None or mhp_declared < 0.0 or mhp_declared > 1.0:
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.stage2.min_holm_p must be finite in [0, 1] (got {st2.get('min_holm_p')!r})"
                    )
            if "is_reference" in st2 and st2.get("is_reference") is not None:
                if not isinstance(st2.get("is_reference"), bool):
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.stage2.is_reference must be bool (got {st2.get('is_reference')!r})"
                    )
            benches = st2.get("benchmarks")
            row_holm_ps: list[float] = []
            row_raw_ps: list[float] = []
            rows_with_raw_only: list[str] = []
            if not isinstance(benches, dict) or not benches:
                hard_fails.append("fidelity: metrics.fidelity.stage2.benchmarks must be a non-empty object")
            else:
                for bname, brow in benches.items():
                    bp = f"metrics.fidelity.stage2.benchmarks.{bname}"
                    if not isinstance(bname, str) or not bname.strip():
                        hard_fails.append("fidelity: metrics.fidelity.stage2.benchmarks keys must be non-empty strings")
                        continue
                    if not isinstance(brow, dict):
                        hard_fails.append(f"fidelity: {bp} must be an object (got {type(brow).__name__})")
                        continue
                    unknown_bk = sorted(set(brow.keys()) - FIDELITY_BENCH_KEYS)
                    if unknown_bk:
                        hard_fails.append(f"fidelity: {bp} contains unknown keys: {unknown_bk}")
                    passed = brow.get("passed")
                    n_total = brow.get("n")
                    pct = _f(brow.get("pct"))
                    passed_ok = isinstance(passed, int) and not isinstance(passed, bool)
                    n_ok = isinstance(n_total, int) and not isinstance(n_total, bool) and n_total > 0
                    if not passed_ok:
                        hard_fails.append(f"fidelity: {bp}.passed must be an integer (got {passed!r})")
                    if not n_ok:
                        hard_fails.append(f"fidelity: {bp}.n must be a positive integer (got {n_total!r})")
                    if passed_ok and n_ok:
                        if passed < 0 or passed > n_total:
                            hard_fails.append(
                                f"fidelity: {bp}.passed ({passed}) must satisfy 0 <= passed <= n ({n_total})"
                            )
                    if pct is None or pct < 0.0 or pct > 100.0:
                        hard_fails.append(
                            f"fidelity: {bp}.pct must be a finite number in [0, 100] (got {brow.get('pct')!r})"
                        )
                    elif passed_ok and n_ok and 0 <= passed <= n_total:
                        expected_pct = (100.0 * passed) / float(n_total)
                        if abs(pct - expected_pct) > 0.15 + 1e-9:
                            hard_fails.append(
                                f"fidelity: {bp}.pct ({pct:.4f}) inconsistent with 100*passed/n ({expected_pct:.4f}, tol 0.15)"
                            )
                    dv: float | None = None
                    if "delta_vs_ref_pp" in brow and brow.get("delta_vs_ref_pp") is not None:
                        dv = _f(brow.get("delta_vs_ref_pp"))
                        if dv is None or dv < -100.0 or dv > 100.0:
                            hard_fails.append(
                                f"fidelity: {bp}.delta_vs_ref_pp must be finite in [-100, 100] (got {brow.get('delta_vs_ref_pp')!r})"
                            )
                    mc_p: float | None = None
                    hm_p: float | None = None
                    for pk in ("mcnemar_p", "holm_p", "mcnemar_holm_p"):
                        if pk in brow and brow.get(pk) is not None:
                            pv = _f(brow.get(pk))
                            if pv is None or pv < 0.0 or pv > 1.0:
                                hard_fails.append(
                                    f"fidelity: {bp}.{pk} must be finite in [0, 1] (got {brow.get(pk)!r})"
                                )
                            elif pk == "mcnemar_p":
                                mc_p = pv
                                row_raw_ps.append(pv)
                            else:
                                hm_p = pv
                                row_holm_ps.append(pv)
                    if mc_p is not None and hm_p is None:
                        rows_with_raw_only.append(bname)
                    if mc_p is not None and hm_p is not None and hm_p + 1e-12 < mc_p:
                        hard_fails.append(
                            f"fidelity: {bp}.holm_p ({hm_p:.6f}) cannot be below raw mcnemar_p ({mc_p:.6f})"
                        )
                    ref_pct_val: float | None = None
                    if "ref_pct" in brow and brow.get("ref_pct") is not None:
                        ref_pct_val = _f(brow.get("ref_pct"))
                        if ref_pct_val is None or ref_pct_val < 0.0 or ref_pct_val > 100.0:
                            hard_fails.append(
                                f"fidelity: {bp}.ref_pct must be finite in [0, 100] (got {brow.get('ref_pct')!r})"
                            )
                    if dv is not None and pct is not None and ref_pct_val is not None:
                        expected_dv = pct - ref_pct_val
                        if abs(dv - expected_dv) > 0.15 + 1e-9:
                            hard_fails.append(
                                f"fidelity: {bp}.delta_vs_ref_pp ({dv:.4f}) inconsistent with pct - ref_pct ({expected_dv:.4f}, tol 0.15)"
                            )
                    for ci_k in ("ci95_half_pp", "wilson_ci95_pp"):
                        if ci_k in brow and brow.get(ci_k) is not None:
                            cv = _f(brow.get(ci_k))
                            if cv is None or cv < 0.0 or cv > 100.0:
                                hard_fails.append(
                                    f"fidelity: {bp}.{ci_k} must be finite in [0, 100] (got {brow.get(ci_k)!r})"
                                )
                            elif passed_ok and n_ok and 0 <= passed <= n_total:
                                expected_ci = _wilson_half_pp(passed, n_total)
                                if abs(cv - expected_ci) > 0.5 + 1e-9:
                                    hard_fails.append(
                                        f"fidelity: {bp}.{ci_k} ({cv:.3f}) inconsistent with Wilson 95% half-width ({expected_ci:.3f}, tol 0.50)"
                                    )
                    ci_lo = _f(brow.get("ci_low")) if brow.get("ci_low") is not None else None
                    ci_hi = _f(brow.get("ci_high")) if brow.get("ci_high") is not None else None
                    p_at_1 = _f(brow.get("pass_at_1")) if brow.get("pass_at_1") is not None else None
                    for bound_k, bound_v in (("ci_low", ci_lo), ("ci_high", ci_hi), ("pass_at_1", p_at_1)):
                        if bound_k in brow and brow.get(bound_k) is not None:
                            if bound_v is None or bound_v < 0.0 or bound_v > 100.0:
                                hard_fails.append(
                                    f"fidelity: {bp}.{bound_k} must be finite in [0, 100] (got {brow.get(bound_k)!r})"
                                )
                    if ci_lo is not None and ci_hi is not None:
                        if ci_lo > ci_hi + 1e-9:
                            hard_fails.append(f"fidelity: {bp}.ci_low ({ci_lo}) > ci_high ({ci_hi})")
                        anchor_val = p_at_1 if p_at_1 is not None else pct
                        if anchor_val is not None and not (ci_lo - 1e-6 <= anchor_val <= ci_hi + 1e-6):
                            hard_fails.append(
                                f"fidelity: {bp} point estimate ({anchor_val}) outside [ci_low={ci_lo}, ci_high={ci_hi}]"
                            )
                    if "verdict" in brow and brow.get("verdict") is not None:
                        bvv = brow.get("verdict")
                        if not isinstance(bvv, str) or bvv not in FIDELITY_VERDICTS:
                            hard_fails.append(
                                f"fidelity: {bp}.verdict must be one of {sorted(FIDELITY_VERDICTS)} (got {bvv!r})"
                            )
            if mhp_declared is not None:
                if rows_with_raw_only:
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.stage2.min_holm_p declared ({mhp_declared:.6f}) but benchmark rows {rows_with_raw_only} carry only raw mcnemar_p without holm_p"
                    )
                if row_holm_ps:
                    actual_min_h = min(row_holm_ps)
                    if abs(mhp_declared - actual_min_h) > 1e-6:
                        hard_fails.append(
                            f"fidelity: metrics.fidelity.stage2.min_holm_p ({mhp_declared:.6f}) != min(row holm_p) ({actual_min_h:.6f})"
                        )
                elif row_raw_ps and mhp_declared + 1e-12 < min(row_raw_ps):
                    hard_fails.append(
                        f"fidelity: metrics.fidelity.stage2.min_holm_p ({mhp_declared:.6f}) < min(row mcnemar_p) ({min(row_raw_ps):.6f})"
                    )


def _validate_waivers(
    raw_waivers: Any,
    *,
    is_anchor: bool,
    receipt_ts: datetime | None,
    now_utc: datetime,
) -> tuple[dict[str, float], list[str]]:
    """Validate strict Tier 0 numeric expiring waivers.

    Rules:
      - Non-waivable checks are always rejected.
      - Performance waivers are strictly disallowed on anchor receipts.
      - Every waiver must declare a finite numeric `max_gap_ratio` (1.0 <= bound <= 2.0).
      - Every waiver must carry an ISO-8601 `expires_utc` (or `expires`) at most 30 days
        from `issued_utc` (or receipt `timestamp_utc`), and must not be expired vs `now_utc`.
      - Optional `measured_gap_ratio` must be numeric, <= `max_gap_ratio`, and <= 2.0.

    Returns `(waived_bounds_by_check, errors)`.
    """
    waived: dict[str, float] = {}
    errors: list[str] = []
    if raw_waivers is None:
        return waived, errors
    if not isinstance(raw_waivers, list):
        return waived, ["waiver_policy: waivers must be a list"]

    seen_checks: set[str] = set()
    for idx, w in enumerate(raw_waivers):
        if not isinstance(w, dict):
            errors.append(f"waiver_policy: waiver[{idx}] must be an object")
            continue
        chk = str(w.get("check") or w.get("id") or "").strip()
        reason = str(w.get("reason") or w.get("evidence") or w.get("note") or "").strip()
        if not chk:
            errors.append(f"waiver_policy: waiver[{idx}] missing 'check' name")
            continue
        if chk in NON_WAIVABLE_CHECKS:
            errors.append(f"waiver_policy: cannot waive non-waivable check '{chk}'")
            continue
        if chk not in KNOWN_WAIVER_CHECKS:
            errors.append(f"waiver_policy: unknown waiver check name '{chk}' is forbidden")
            continue
        if chk in seen_checks:
            errors.append(f"waiver_policy: duplicate waiver for check '{chk}' is forbidden")
            continue
        seen_checks.add(chk)
        if len(reason) < 10:
            errors.append(f"waiver_policy: waiver for '{chk}' needs concrete measured evidence (>=10 chars)")
            continue

        # Rule: performance waivers disallowed on anchors
        if is_anchor:
            errors.append(f"waiver_policy: performance waiver for '{chk}' is disallowed on anchor receipts")
            continue

        # Rule: numeric bound required and <= 2.0x
        raw_bound = None
        for bkey in ("max_gap_ratio", "gap_ratio", "max_ratio", "bound"):
            if bkey in w and w.get(bkey) is not None:
                raw_bound = w.get(bkey)
                break
        if raw_bound is None:
            errors.append(
                f"waiver_policy: waiver for '{chk}' must specify a numeric bound (e.g. max_gap_ratio <= {WAIVER_MAX_GAP_RATIO:.1f})"
            )
            continue
        bound = _f(raw_bound)
        if bound is None:
            errors.append(
                f"waiver_policy: waiver for '{chk}' max_gap_ratio must be a finite number (got {raw_bound!r})"
            )
            continue
        if bound < 1.0 or bound > WAIVER_MAX_GAP_RATIO + 1e-9:
            errors.append(
                f"waiver_policy: waiver for '{chk}' max_gap_ratio={bound:.3f} must be in [1.0, {WAIVER_MAX_GAP_RATIO:.1f}] (waivers never cover gaps > 2.0x)"
            )
            continue

        # Optional measured_gap_ratio check on the waiver object itself
        if "measured_gap_ratio" in w and w.get("measured_gap_ratio") is not None:
            mg = _f(w.get("measured_gap_ratio"))
            if mg is None or mg < 0.0:
                errors.append(
                    f"waiver_policy: waiver for '{chk}' has invalid measured_gap_ratio ({w.get('measured_gap_ratio')!r})"
                )
                continue
            if mg > WAIVER_MAX_GAP_RATIO + 1e-9:
                errors.append(
                    f"waiver_policy: waiver for '{chk}' measured_gap_ratio={mg:.3f}x exceeds 2.0x hard ceiling"
                )
                continue
            if mg > bound + 1e-9:
                errors.append(
                    f"waiver_policy: waiver for '{chk}' measured_gap_ratio={mg:.3f}x exceeds bound max_gap_ratio={bound:.3f}x"
                )
                continue

        # Rule: expiry date required, issued_utc <= now (+5m skew), expires_utc <= issued+30d AND <= now+30d, unexpired
        raw_exp = w.get("expires_utc") if w.get("expires_utc") is not None else w.get("expires")
        exp_dt = _parse_iso_utc(raw_exp)
        if exp_dt is None:
            errors.append(
                f"waiver_policy: waiver for '{chk}' must carry a valid ISO-8601 expires_utc/expires date (got {raw_exp!r})"
            )
            continue
        raw_issued = w.get("issued_utc") if w.get("issued_utc") is not None else w.get("created_utc")
        if raw_issued is not None:
            issued_dt = _parse_iso_utc(raw_issued)
            if issued_dt is None:
                errors.append(
                    f"waiver_policy: waiver for '{chk}' has invalid ISO-8601 issued_utc ({raw_issued!r})"
                )
                continue
        else:
            issued_dt = receipt_ts
        if issued_dt is None:
            errors.append(
                f"waiver_policy: waiver for '{chk}' requires valid issued_utc (or receipt timestamp_utc) to bound 30-day expiry"
            )
            continue
        if issued_dt > now_utc + MAX_FUTURE_CLOCK_SKEW:
            errors.append(
                f"waiver_policy: waiver for '{chk}' issued_utc ({issued_dt.isoformat()}) is in the future vs now ({now_utc.isoformat()})"
            )
            continue
        if exp_dt < issued_dt:
            errors.append(
                f"waiver_policy: waiver for '{chk}' expires_utc ({exp_dt.date()}) precedes issued_utc ({issued_dt.date()})"
            )
            continue
        span = exp_dt - issued_dt
        if span > timedelta(days=WAIVER_MAX_EXPIRY_DAYS):
            errors.append(
                f"waiver_policy: waiver for '{chk}' expiry window ({span.total_seconds() / 86400.0:.1f}d) exceeds {WAIVER_MAX_EXPIRY_DAYS}-day maximum"
            )
            continue
        future_span = exp_dt - now_utc
        if future_span > timedelta(days=WAIVER_MAX_EXPIRY_DAYS):
            errors.append(
                f"waiver_policy: waiver for '{chk}' expires_utc ({exp_dt.isoformat()}) exceeds {WAIVER_MAX_EXPIRY_DAYS}-day maximum from now ({now_utc.isoformat()})"
            )
            continue
        if exp_dt <= now_utc:
            errors.append(
                f"waiver_policy: waiver for '{chk}' is EXPIRED (expires_utc={exp_dt.isoformat()} <= now={now_utc.isoformat()})"
            )
            continue

        waived[chk] = min(bound, WAIVER_MAX_GAP_RATIO)

    return waived, errors


def _waiver_covers(waived: dict[str, float], check_names: tuple[str, ...], gap_ratio: float) -> bool:
    """Return True iff a valid waiver exists for any name in `check_names` AND `1.0 <= gap_ratio <= bound <= 2.0`."""
    bounds = [waived[c] for c in check_names if c in waived]
    if not bounds:
        return False
    allowed_bound = min(min(bounds), WAIVER_MAX_GAP_RATIO)
    if (
        gap_ratio is None
        or isinstance(gap_ratio, bool)
        or not isinstance(gap_ratio, (int, float))
        or not math.isfinite(gap_ratio)
        or gap_ratio < 1.0
        or gap_ratio > WAIVER_MAX_GAP_RATIO + 1e-9
    ):
        return False
    return gap_ratio <= allowed_bound + 1e-9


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


def _check_sim_host_bw_upper_bound(data: dict[str, Any], hard_fails: list[str]) -> None:
    """Require every SIM receipt to explicitly record host real memory bandwidth upper bound (GB/s)."""
    if not _is_simulated_receipt_data(data):
        return

    rig = data.get("rig") if isinstance(data.get("rig"), dict) else {}
    hw = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
    topo = data.get("topology") if isinstance(data.get("topology"), dict) else {}
    nodes = topo.get("nodes") if isinstance(topo.get("nodes"), list) else []

    candidates: list[tuple[str, Any]] = []
    if "sim_host_bw_upper_bound_gbps" in data:
        candidates.append(("sim_host_bw_upper_bound_gbps", data.get("sim_host_bw_upper_bound_gbps")))
    if "sim_host_bw_upper_bound_gbps" in hw:
        candidates.append(("hardware.sim_host_bw_upper_bound_gbps", hw.get("sim_host_bw_upper_bound_gbps")))
    rig_sim = rig.get("simulated")
    if isinstance(rig_sim, dict) and "sim_host_bw_upper_bound_gbps" in rig_sim:
        candidates.append(("rig.simulated.sim_host_bw_upper_bound_gbps", rig_sim.get("sim_host_bw_upper_bound_gbps")))
    for idx, tn in enumerate(nodes):
        if isinstance(tn, dict) and isinstance(tn.get("simulated"), dict):
            nsim = tn["simulated"]
            if "sim_host_bw_upper_bound_gbps" in nsim:
                candidates.append(
                    (f"topology.nodes[{idx}].simulated.sim_host_bw_upper_bound_gbps", nsim.get("sim_host_bw_upper_bound_gbps"))
                )

    if not candidates:
        hard_fails.append(
            "sim_host_bw_upper_bound: SIM receipt must explicitly record positive numeric sim_host_bw_upper_bound_gbps (host real memory bandwidth upper bound)"
        )
        return

    valid_found = False
    for path, raw_v in candidates:
        fv = _f(raw_v)
        if fv is None or fv <= 0.0:
            hard_fails.append(
                f"sim_host_bw_upper_bound: {path} must be a finite positive number (got {raw_v!r})"
            )
        else:
            valid_found = True
    if not valid_found:
        hard_fails.append(
            "sim_host_bw_upper_bound: SIM receipt lacks a valid positive numeric sim_host_bw_upper_bound_gbps"
        )


def _check_thinking_mode(data: dict[str, Any], hard_fails: list[str]) -> None:
    """Require explicit `thinking_mode` (`'on'`, `'off'`, `'budget:<N>'`, or bool)."""
    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    eng = data.get("engine") if isinstance(data.get("engine"), dict) else {}

    found_path: str | None = None
    found_val: Any = None
    for path, container in (("config.thinking_mode", cfg), ("engine.thinking_mode", eng), ("thinking_mode", data)):
        if "thinking_mode" in container and container.get("thinking_mode") is not None:
            found_path = path
            found_val = container.get("thinking_mode")
            break

    if found_path is None:
        hard_fails.append(
            "thinking_mode: receipt must explicitly record thinking_mode ('on', 'off', 'budget:<N>', or bool)"
        )
        return

    if isinstance(found_val, bool):
        return
    if isinstance(found_val, str):
        norm = found_val.strip().lower()
        if norm in ("on", "off") or THINKING_BUDGET_RX.fullmatch(norm):
            return
    hard_fails.append(
        f"thinking_mode: {found_path} must be 'on', 'off', 'budget:<positive_int>', or bool (got {found_val!r})"
    )


def _check_provenance(
    data: dict[str, Any],
    *,
    mode: str,
    now_utc: datetime,
    hard_fails: list[str],
) -> datetime | None:
    """Fail-closed provenance check returning parsed receipt `timestamp_utc` if valid."""
    prov = data.get("provenance") if isinstance(data.get("provenance"), dict) else {}
    from tools.affected_benchmarks import (
        infer_receipt_mode_from_obj,
        infer_receipt_model_slug_from_obj,
        infer_receipt_remote_quant_family_from_obj,
        load_catalog_data,
    )

    try:
        remote = infer_receipt_remote_quant_family_from_obj(data)
        if remote and mode == "standalone":
            resolved_mode = infer_receipt_mode_from_obj(data)
            topo = data.get("topology") if isinstance(data.get("topology"), dict) else {}
            cfg_obj = data.get("config") if isinstance(data.get("config"), dict) else {}
            pl_obj = topo.get("placement") if isinstance(topo.get("placement"), dict) else {}
            topo_model = topo.get("model") if isinstance(topo.get("model"), dict) else {}
            top_model = data.get("model") if isinstance(data.get("model"), dict) else {}
            raw_mask = (
                pl_obj.get("local_layer_mask")
                if pl_obj.get("local_layer_mask") is not None
                else (
                    top_model.get("local_layer_mask")
                    if top_model.get("local_layer_mask") is not None
                    else cfg_obj.get("local_layer_mask")
                )
            )
            total_layers_raw = (
                topo_model.get("layers")
                if topo_model.get("layers") is not None
                else (
                    top_model.get("layers")
                    if top_model.get("layers") is not None
                    else cfg_obj.get("total_layers")
                )
            )
            self_layers = (
                int(total_layers_raw)
                if isinstance(total_layers_raw, int) and not isinstance(total_layers_raw, bool) and total_layers_raw > 1
                else 0
            )
            cat_layers = 0
            try:
                cat_models = load_catalog_data()["models"]
                slug = infer_receipt_model_slug_from_obj(data, cat_models) or (
                    str(top_model.get("slug") or "").strip() or None
                )
                for entry in cat_models:
                    if slug and entry.get("slug") == slug and isinstance(entry.get("layers"), int):
                        cat_layers = int(entry["layers"])
                        break
            except (OSError, KeyError, TypeError, ValueError):
                cat_layers = 0
            if cat_layers > 1:
                total_layers = cat_layers if (self_layers == 0 or self_layers == cat_layers) else 0
            else:
                total_layers = self_layers
            valid_local_sandwich = False
            if resolved_mode == "standalone_cuda" and isinstance(raw_mask, str) and raw_mask.strip() and total_layers > 1:
                from cli.catalog import parse_layer_mask_spec
                try:
                    parsed_mask = parse_layer_mask_spec(raw_mask.strip(), total_layers)
                    valid_local_sandwich = 1 <= len(parsed_mask) < total_layers
                except ValueError:
                    valid_local_sandwich = False
            if not valid_local_sandwich:
                hard_fails.append("provenance: standalone runs cannot have a different remote_quant_family")
    except ValueError as exc:
        hard_fails.append(f"provenance: {exc}")
    raw_ts = data.get("timestamp_utc") if data.get("timestamp_utc") is not None else prov.get("timestamp_utc")
    ts_dt = _parse_iso_utc(raw_ts)
    if ts_dt is None:
        hard_fails.append(f"provenance: missing or invalid ISO-8601 timestamp_utc ({raw_ts!r})")
    elif ts_dt > now_utc + MAX_FUTURE_CLOCK_SKEW:
        hard_fails.append(
            f"provenance: future timestamp_utc ({ts_dt.isoformat()}) exceeds now ({now_utc.isoformat()})"
        )

    raw_fp = data.get("kernel_fingerprint") if data.get("kernel_fingerprint") is not None else prov.get("kernel_fingerprint")
    if not isinstance(raw_fp, str) or not HEX_FINGERPRINT_RX.fullmatch(raw_fp.strip()):
        hard_fails.append(f"provenance: missing or invalid hex kernel_fingerprint ({raw_fp!r})")

    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    split_present: dict[str, bool] = {}
    for split_key in ("numerics_fingerprint", "performance_fingerprint"):
        raw_split = (
            data.get(split_key)
            if data.get(split_key) is not None
            else (prov.get(split_key) if prov.get(split_key) is not None else cfg.get(split_key))
        )
        split_present[split_key] = raw_split is not None
        if raw_split is not None:
            if not isinstance(raw_split, str) or not HEX_FINGERPRINT_RX.fullmatch(raw_split.strip()):
                hard_fails.append(f"provenance: invalid hex {split_key} ({raw_split!r})")
    if split_present["numerics_fingerprint"] != split_present["performance_fingerprint"]:
        hard_fails.append(
            "provenance: numerics_fingerprint and performance_fingerprint must be recorded together when split fingerprints are present"
        )

    if mode == "standalone":
        eng = data.get("engine") if isinstance(data.get("engine"), dict) else {}
        mdl = data.get("model") if isinstance(data.get("model"), dict) else {}
        if not (isinstance(eng.get("runner"), str) and eng["runner"].strip()) and not (
            isinstance(eng.get("version"), str) and eng["version"].strip()
        ):
            hard_fails.append("provenance: standalone baseline must record engine.runner or engine.version")
        tuning_ref = eng.get("metal_tuning_table") or eng.get("tuning_table") or prov.get("tuning_table")
        if not isinstance(tuning_ref, str) or not tuning_ref.strip():
            hard_fails.append("provenance: standalone baseline must record engine.metal_tuning_table or engine.tuning_table")
        if not isinstance(mdl.get("slug"), str) or not mdl["slug"].strip():
            hard_fails.append("provenance: standalone baseline must record model.slug")
        if not isinstance(mdl.get("hf_repo"), str) or not mdl["hf_repo"].strip():
            hard_fails.append("provenance: standalone baseline must record model.hf_repo")
        qf = mdl.get("quant_family") or data.get("quant_family")
        if not isinstance(qf, str) or not qf.strip():
            hard_fails.append("provenance: standalone baseline must record model.quant_family")
    else:
        mt = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
        rf = mt.get("roofline") if isinstance(mt.get("roofline"), dict) else {}
        ef = rf.get("empirical_floors") if isinstance(rf.get("empirical_floors"), dict) else {}
        if not ef:
            hard_fails.append("provenance: missing required metrics.roofline.empirical_floors")
        else:
            bps = ef.get("batch_points")
            if data.get("fingerprint_schema") == 2:
                from bench.regression_budget import paired_probe_errors

                hard_fails.extend(f"provenance: {msg}" for msg in paired_probe_errors(bps))
            if not isinstance(bps, list) or not bps:
                hard_fails.append("provenance: metrics.roofline.empirical_floors.batch_points must be a non-empty list")
            else:
                for bidx, bp in enumerate(bps):
                    if not isinstance(bp, dict) or not bp:
                        hard_fails.append(
                            f"provenance: metrics.roofline.empirical_floors.batch_points[{bidx}] must be a non-empty object"
                        )
                        continue
                    raw_b = bp.get("batch")
                    bf = _f(raw_b)
                    if bf is None or bf < 1.0 or float(int(bf)) != bf:
                        hard_fails.append(
                            f"provenance: metrics.roofline.empirical_floors.batch_points[{bidx}].batch must be an integer >= 1 (got {raw_b!r})"
                        )
                    for tk in ("t_mem_copy_us", "t_relaxed_us", "t_exact_us"):
                        tv = _f(bp.get(tk))
                        if tv is None or tv <= 0.0:
                            hard_fails.append(
                                f"provenance: metrics.roofline.empirical_floors.batch_points[{bidx}].{tk} must be finite > 0 (got {bp.get(tk)!r})"
                            )
            missing_ef = []
            if not (isinstance(ef.get("chip_slug"), str) and ef["chip_slug"].strip()):
                missing_ef.append("chip_slug")
            if not (
                (isinstance(ef.get("model_id"), str) and ef["model_id"].strip())
                or (isinstance(ef.get("shape"), str) and ef["shape"].strip())
            ):
                missing_ef.append("model_id/shape")
            if not (isinstance(ef.get("quant_family"), str) and ef["quant_family"].strip()):
                missing_ef.append("quant_family")
            if not (isinstance(ef.get("source"), str) and ef["source"].strip()):
                missing_ef.append("source")
            if missing_ef:
                hard_fails.append(
                    f"provenance: metrics.roofline.empirical_floors missing required provenance field(s): {', '.join(missing_ef)}"
                )
    return ts_dt


_VALID_SCHEDULE_FAMILIES: frozenset[str] = frozenset({
    "staggered_2mb_cabi",
    "two_lane_intra_layer",
    "serial",
    "standalone",
})


_TELEMETRY_V2_NONNEG_COUNTERS = frozenset({
    "window_calls",
    "window_rows",
    "pingpong_calls",
    "decode_rpc_calls",
    "rpc_calls",
    "calls",
    "rows",
    "rpc_rows",
    "wire_bytes_tx",
    "wire_bytes_rx",
    "tx_bytes",
    "rx_bytes",
    "dspark_calls",
    "fp8_wire_calls",
    "dflash_rounds",
    "draft_tokens_proposed",
    "draft_tokens_accepted",
})


def certified_windows(data: dict, mode: str, sha: str) -> list[str]:
    """The certification CLI requires full telemetry coverage, including the optional drafter."""
    from bench.regression_budget import certified_stream_counts, check_paired_streams, native_window_activity

    def _positive(value: Any) -> bool:
        return type(value) in (int, float) and value > 0 and math.isfinite(value)

    failures = []
    try:
        metrics = data["metrics"]
        try:
            check_paired_streams(metrics, sha)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            failures.append(f"parity_integrity: invalid paired run: {exc}")
        runs = [("primary", metrics)]
        if "opt_in_drafter" in metrics:
            extra = metrics["opt_in_drafter"]
            if extra["run_config"]["commit"] != sha:
                failures.append("engine_identity: optional drafter used a different engine")
            runs.append(("opt_in_drafter", extra))
        for name, run in runs:
            try:
                counts = certified_stream_counts(run)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                failures.append(f"parity_integrity: {name} missing or invalid stream evidence: {exc}")
                continue
            levels = set(counts)
            windows = run["concurrency_stats"]
            if set(windows) != {f"c{c}" for c in levels}:
                failures.append(f"telemetry_v2: {name} windows differ from measured concurrency")
            for c in levels:
                row = windows[f"c{c}"]
                schedule = row.get("schedule_family")
                if (type(row.get("telemetry_version")) is not int or row["telemetry_version"] != 2
                        or type(row.get("concurrency")) is not int or row["concurrency"] != c
                        or row.get("delta_valid") is not True or schedule not in _VALID_SCHEDULE_FAMILIES
                        or not native_window_activity(row)
                        or type(row.get("total_out_tokens")) is not int
                        or row.get("generation_tokens_total") != row.get("total_out_tokens")
                        or type(row.get("total_decode_tokens")) is not int
                        or (row["total_out_tokens"], row["total_decode_tokens"]) != counts[c]
                        or (schedule == "standalone") != (mode == "standalone")
                        or not _positive(row.get("decode_window_s")) or not _positive(row.get("total_decode_tokens"))):
                    failures.append(f"telemetry_v2: invalid {name} window at C={c}")
        if mode != "standalone":
            # Compare identical rotation histories. Check immediate reuse
            # separately so a cache hit cannot conceal a slow first pass.
            floors = metrics["roofline"]["empirical_floors"]
            probe = floors.get("dvfs", {})
            times = [probe.get(k) for k in ("cold_median_us", "hot_median_us", "active_median_us",
                                             "repeat_median_us", "active_repeat_median_us")]
            limits = {"groups": (1, 4096), "iters": (1, 8192), "period_us": (0, 1000),
                      "min_gap_us": (0, 10000), "window_ms": (20, 2**32 - 1)}
            if (probe.get("method") != "rotated_exact_v3" or probe.get("rotations") != 8
                    or probe.get("order") != "guard_idle_idle_guard" or probe.get("settle_gaps") != 20
                    or probe.get("keep_hot") is not True
                    or any(type(probe.get(k)) is not int or not lo <= probe[k] <= hi
                           for k, (lo, hi) in limits.items())
                    or not all(_positive(probe.get(k)) for k in
                               ("guard_median_us", "guard_peak_us", "elapsed_median_us", "dispatches_median"))
                    or probe["elapsed_median_us"] < 20000
                    or probe["guard_median_us"] > probe["elapsed_median_us"]):
                failures.append("dvfs_droop_ratio: invalid rotation history or guard settings")
            b1 = [p for p in floors.get("batch_points", []) if p.get("batch") == 1]
            ratio = floors.get("dvfs_droop_ratio")
            if (not all(map(_positive, times)) or not _positive(ratio)
                    or len(b1) != 1 or probe.get("gap_ms") != 20
                    or type(probe.get("pairs")) is not int or probe["pairs"] < 2 or probe["pairs"] % 2
                    or probe["pairs"] != b1[0].get("pairs")
                    or not math.isclose(ratio, max(times[0] / min(times[1:3]), times[3] / times[4]), rel_tol=1e-7)):
                failures.append("dvfs_droop_ratio: missing or inconsistent active and replay controls")
            for key in ("guarded_block_ratios", "pulse_medians_us"):
                blocks = probe.get(key)
                if not isinstance(blocks, list) or len(blocks) != 2 or not all(map(_positive, blocks)):
                    failures.append(f"dvfs_droop_ratio: missing ordered {key}")
            for key in ("dag_bound", "shadow_v3"):
                if metrics["roofline"][key].get("informational") is not True:
                    failures.append(f"telemetry_v2: missing informational {key} report")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        failures.append(f"telemetry_v2: incomplete certification evidence: {exc}")
    return failures


def _check_telemetry_v2_and_concurrency_stats(
    mt: dict[str, Any],
    *,
    mode: str,
    hard_fails: list[str],
    root_data: dict[str, Any] | None = None,
) -> None:
    """Validate optional `telemetry_version`, `schedule_family`, and per-C `concurrency_stats`.

    Non-breaking for legacy v1 receipts; fails closed when `telemetry_version >= 2` or
    `concurrency_stats` are present with malformed schema, invalid `schedule_family`,
    empty snapshots, non-bool delta flags, or negative/non-finite timer/counter/bucket values.
    """
    bd = mt.get("breakdown") if isinstance(mt.get("breakdown"), dict) else {}
    tel = mt.get("telemetry") if isinstance(mt.get("telemetry"), dict) else {}

    def _validate_snap(snap: Any, path: str, *, allow_empty: bool = False) -> None:
        if not isinstance(snap, dict):
            hard_fails.append(f"telemetry_v2: {path} must be a JSON object (got {type(snap).__name__})")
            return
        if not allow_empty and not snap:
            hard_fails.append(f"telemetry_v2: {path} must not be empty")
            return
        if "telemetry_version" in snap and snap["telemetry_version"] is not None:
            tv = snap["telemetry_version"]
            if isinstance(tv, bool) or not isinstance(tv, int) or tv < 1:
                hard_fails.append(f"telemetry_v2: {path}.telemetry_version must be integer >= 1 (got {tv!r})")
            elif tv >= 2 and mode != "standalone":
                sf = snap.get("schedule_family")
                if not isinstance(sf, str) or sf not in _VALID_SCHEDULE_FAMILIES:
                    hard_fails.append(
                        f"telemetry_v2: {path}.schedule_family must be one of {sorted(_VALID_SCHEDULE_FAMILIES)} "
                        f"when telemetry_version >= 2 (got {sf!r})"
                    )
        if "schedule_family" in snap and snap["schedule_family"] is not None:
            sf = snap["schedule_family"]
            if not isinstance(sf, str) or sf not in _VALID_SCHEDULE_FAMILIES:
                hard_fails.append(
                    f"telemetry_v2: {path}.schedule_family invalid ({sf!r}; expected one of {sorted(_VALID_SCHEDULE_FAMILIES)})"
                )
        for bf in ("is_decode_delta", "delta_valid"):
            if bf in snap and snap[bf] is not None and not isinstance(snap[bf], bool):
                hard_fails.append(f"telemetry_v2: {path}.{bf} must be a boolean (got {snap[bf]!r})")
        for k, v in snap.items():
            ks = str(k)
            if v is None:
                continue
            if (
                ks.startswith("us_")
                or ks.startswith("prefill_")
                or ks.endswith("_ms")
                or ks in _TELEMETRY_V2_NONNEG_COUNTERS
            ):
                # Skip boolean flags like `prefill_compress_enabled`
                if isinstance(v, bool):
                    continue
                fv = _f(v)
                if fv is None or fv < 0.0:
                    hard_fails.append(f"telemetry_v2: {path}.{ks} must be finite >= 0 (got {v!r})")
            elif ks in ("window_row_buckets", "row_buckets"):
                if not isinstance(v, dict):
                    hard_fails.append(f"telemetry_v2: {path}.{ks} must be a JSON object (got {type(v).__name__})")
                else:
                    for bk, bv in v.items():
                        if isinstance(bv, dict):
                            for mk, mv in bv.items():
                                if mv is None:
                                    continue
                                fmv = _f(mv)
                                if fmv is None or fmv < 0.0:
                                    hard_fails.append(
                                        f"telemetry_v2: {path}.{ks}.{bk}.{mk} must be finite >= 0 (got {mv!r})"
                                    )
                        else:
                            fbv = _f(bv)
                            if fbv is None or fbv < 0.0:
                                hard_fails.append(
                                    f"telemetry_v2: {path}.{ks}.{bk} must be finite >= 0 (got {bv!r})"
                                )

    if isinstance(root_data, dict) and "afd_stats" in root_data and root_data["afd_stats"] is not None:
        _validate_snap(root_data["afd_stats"], "afd_stats", allow_empty=True)

    for container, prefix in ((mt, "metrics"), (bd, "metrics.breakdown"), (tel, "metrics.telemetry")):
        for key in ("afd_stats", "afd_stats_c1"):
            if key in container and container[key] is not None:
                _validate_snap(container[key], f"{prefix}.{key}", allow_empty=(key == "afd_stats"))
        if "concurrency_stats" in container and container["concurrency_stats"] is not None:
            cs = container["concurrency_stats"]
            if not isinstance(cs, dict):
                hard_fails.append(
                    f"telemetry_v2: {prefix}.concurrency_stats must be a JSON object (got {type(cs).__name__})"
                )
            elif not cs:
                hard_fails.append(f"telemetry_v2: {prefix}.concurrency_stats must not be empty")
            else:
                for ck, cv in cs.items():
                    if not re.fullmatch(r"c[1-9][0-9]*", str(ck)):
                        hard_fails.append(
                            f"telemetry_v2: {prefix}.concurrency_stats key {ck!r} must match c<N> (e.g. c1, c2, c4, c8, c16)"
                        )
                        continue
                    _validate_snap(cv, f"{prefix}.concurrency_stats.{ck}", allow_empty=False)


def minimum_decode_histogram(c: dict) -> list[tuple[int, int]]:
    """Assign the smallest possible RPCs to decode when row bins also include prompts."""
    buckets = c.get("row_buckets")
    limits = {"b1": (1, 1), "b2_4": (2, 4), "b5_16": (5, 16), "b17p": (17, None)}
    if not isinstance(buckets, dict) or set(buckets) != set(limits):
        raise ValueError("missing mixed RPC histogram")
    for key in ("rpc_calls", "decode_rpc_calls", "prefill_rpc_calls", "rpc_rows"):
        if type(c.get(key)) is not int or c[key] <= 0:
            raise ValueError("invalid mixed RPC count")
    remaining = c["decode_rpc_calls"]
    total = lo_rows = hi_rows = 0
    bins = []
    for name, (lo, hi) in limits.items():
        b = buckets[name]
        if not isinstance(b, dict) or type(b.get("calls")) is not int or b["calls"] < 0:
            raise ValueError("invalid mixed RPC histogram")
        calls = b["calls"]
        total += calls
        lo_rows += calls * lo
        hi_rows += calls * (hi or c["rpc_rows"])
        keep = min(remaining, calls)
        if keep:
            bins.append((lo, keep))
            remaining -= keep
    if (remaining or total != c["rpc_calls"] or total != c["decode_rpc_calls"] + c["prefill_rpc_calls"]
            or not lo_rows <= c["rpc_rows"] <= hi_rows):
        raise ValueError("mixed RPC histogram disagrees with counts")
    return bins


def native_rpc_intervals(run: dict[str, Any]) -> dict[str, float] | None:
    """Reconstruct non-additive C=1 timing from one native window, in us per RPC and ms per step.

    A request can have two live lanes. The coordinator measures both RPCs in
    full, while the upper stage spans their overlap once. The endpoint reports
    its complete service time, including waits for a second Metal rank.
    """
    if run.get("fingerprint_schema") != 2:
        return None
    mt = run.get("metrics")
    if not isinstance(mt, dict):
        raise ValueError("missing measurements")
    bd = mt.get("breakdown")
    stats = mt.get("concurrency_stats")
    cfg = run.get("config")
    if not isinstance(cfg, dict) or type(cfg.get("remote_layers")) is not int or cfg["remote_layers"] <= 0:
        raise ValueError("missing remote layer count")
    if not isinstance(bd, dict) or bd.get("kind") != "worker_rpc" or bd.get("nonadditive") is not True:
        raise ValueError("missing non-additive worker timings")
    c = stats.get("c1") if isinstance(stats, dict) else None
    sa = bd.get("step_anatomy")
    workers = bd.get("workers")
    if (not isinstance(c, dict) or c.get("telemetry_version") != 2 or c.get("delta_valid") is not True
            or not isinstance(sa, dict) or not isinstance(workers, list) or len(workers) != 1
            or not isinstance(workers[0], dict)):
        raise ValueError("expected one endpoint and a native C=1 delta")

    topo = run.get("topology")
    nodes = topo.get("nodes") if isinstance(topo, dict) else None
    metal_nodes = [n for n in nodes if isinstance(n, dict) and n.get("kind") == "metal"] if isinstance(nodes, list) else []
    first_metal = metal_nodes[0].get("id") if metal_nodes else None
    if not first_metal or workers[0].get("node_id") != first_metal:
        raise ValueError("worker timing does not identify the first Metal rank")
    wi = c.get("worker_info") if isinstance(c.get("worker_info"), dict) else {}
    run_cfg = mt.get("run_config") if isinstance(mt.get("run_config"), dict) else {}
    if c.get("concurrency") != 1 or mt.get("schedule_family") != c.get("schedule_family"):
        raise ValueError("inconsistent C=1 schedule")

    def number(row, k, *, zero=False):
        v = _f(row.get(k))
        if v is None or v < 0 or (not zero and v == 0):
            raise ValueError(f"invalid {k}")
        return v

    def count(k, *, zero=False):
        if type(c.get(k)) is not int:
            raise ValueError(f"missing count {k}")
        return number(c, k, zero=zero)

    def match(row, k, v):
        if not math.isclose(number(row, k, zero=True), v, rel_tol=1e-7, abs_tol=1e-6):
            raise ValueError(f"{k} disagrees with native C=1")

    family = c.get("schedule_family")
    inclusive = False
    bounds = {}
    overlap_queue_us = 0.0
    local = number(sa, "c1_coord_local_ms", zero=True)
    if family == "staggered_2mb_cabi":
        steps = count("window_calls")
        pingpong = count("pingpong_calls", zero=True)
        remote = count("total_layers") - count("local_layers", zero=True)
        if remote != cfg["remote_layers"] or pingpong > steps or count("window_rows") < steps + pingpong:
            raise ValueError("invalid remote layer or lane count")
        calls = (steps + pingpong) * remote
        gpu, wall, rtt = (number(c, k) / calls for k in ("us_mac_gpu", "us_mac_wall", "us_wire_rtt"))
        scale = 1.0 / (steps * 1000)
        pieces = {k: number(c, "us_" + k, zero=True) * scale
                  for k in ("l0_to_k", "upper_total", "rtx_upper_only", "lm_head", "dspark")}
        for name, interval in pieces.items():
            match(sa, name + "_ms", interval)
        outside = pieces["l0_to_k"] + pieces["lm_head"] + pieces["dspark"]
        match(sa, "c1_coord_local_ms", outside + pieces["rtx_upper_only"])
        match(sa, "c1_step_ms", number(c, "decode_window_s") * 1000 / steps)
        match(sa, "pingpong_calls", pingpong)
        match(sa, "avg_rows_per_window", count("window_rows") / steps)
        match(workers[0], "avg_rows_per_window", count("window_rows") / (steps + pingpong))
        accounted = outside + pieces["upper_total"]
        if pieces["upper_total"] <= 0:
            raise ValueError("missing upper-stage wall time")
        # Single-Mac serial-queue provable GPU-busy overlap:
        # Use (us_upper_total + us_lm_head) / calls as the conservative RPC
        # envelope so engines that subtract hidden LM-head overlap from
        # us_upper_total (e.g. DeepSeek-V4.1) can never over-credit. Fail closed
        # on single-queue verification (run_config.worker_dual_queue is False),
        # worker-reported avg_queue_wait_us > 0, and envelope consistency
        # (gpu <= envelope, wall <= 2*envelope); if unmet, grant zero credit
        # rather than rejecting raw-passing runs.
        envelope_us = (number(c, "us_upper_total") + number(c, "us_lm_head", zero=True)) / calls
        qw_raw = wi.get("avg_queue_wait_us") if wi else None
        if qw_raw is not None:
            qw = _f(qw_raw)
            if qw is None or qw < 0:
                raise ValueError("invalid worker_info.avg_queue_wait_us")
        else:
            qw = None
        if (len(metal_nodes) == 1 and pingpong > 0
                and qw is not None and qw > 0
                and run_cfg.get("worker_dual_queue") is False
                and gpu <= envelope_us * 1.001
                and wall <= 2.0 * envelope_us * 1.001):
            provable_busy_overlap = max(0.0, wall + gpu - 2.0 * envelope_us)
            max_sibling_gpu = gpu * (2.0 * pingpong / (steps + pingpong))
            overlap_queue_us = min(provable_busy_overlap, max(0.0, wall - gpu), max_sibling_gpu, qw)
    elif family in ("two_lane_intra_layer", "serial"):
        remote = count("remote_layers")
        if remote != cfg["remote_layers"]:
            raise ValueError("inconsistent remote layer count")
        inclusive = "calls" in c and "rpc_calls" not in c
        if inclusive:
            # Qwen4 includes prompt RPCs. Both its reported interval and its
            # residual are request-wide, so the additive check is appropriate.
            calls = count("calls")
            gpu = number(c, "avg_mac_gpu_us")
            wall = number(c, "avg_mac_wall_us")
            rtt = wall + number(c, "avg_net_us")
            match(workers[0], "avg_rows_per_window", count("rows") / calls)
            prompts = mt.get("c1")
            rows = prompts.get("prompts") if isinstance(prompts, dict) else None
            if not isinstance(rows, dict) or not rows or not all(isinstance(row, dict) for row in rows.values()):
                raise ValueError("missing per-request wall measurements")
            seconds = sum(number(row, "wall_s") for row in rows.values())
            exposed_us = rtt
        else:
            calls = count("decode_rpc_calls")
            gpu, wall, rtt = (number(c, k) for k in
                              ("avg_decode_mac_gpu_us", "avg_decode_mac_wall_us", "avg_decode_wire_rtt_us"))
            prefill = count("prefill_rpc_calls", zero=True)
            if count("rpc_calls") != prefill + calls or count("rpc_rows") < prefill + calls:
                raise ValueError("inconsistent RPC totals")
            if "decode_rpc_rows" in c:
                if count("decode_rpc_rows") + prefill > count("rpc_rows"):
                    raise ValueError("inconsistent decode rows")
                match(workers[0], "avg_rows_per_window", count("decode_rpc_rows") / calls)
            elif c.get("prefill_rpc_calls") == 0:
                match(workers[0], "avg_rows_per_window", count("rpc_rows") / calls)
            elif workers[0].get("avg_rows_per_window") is not None:
                raise ValueError("decode row count unavailable")
            else:
                bins = minimum_decode_histogram(c)
                bounds["min_decode_rows_per_rpc"] = sum(width * n for width, n in bins) / calls
                match(workers[0], "all_rpc_rows_mean", c["rpc_rows"] / c["rpc_calls"])
            blocked = number(c, "avg_decode_recv_blocked_us", zero=True) if "avg_decode_recv_blocked_us" in c else 0.
            if blocked > rtt * 1.001:
                raise ValueError("blocked receive exceeds RPC time")
            exposed_us = blocked or rtt
            seconds = number(c, "decode_window_s")
        steps = calls / remote
        scale = 1.0 / (steps * 1000)
        match(sa, "c1_step_ms", seconds * 1000 / steps)
        accounted = local + exposed_us * calls * scale
        match(sa, "c1_coord_local_ms", seconds * 1000 / steps - exposed_us * calls * scale)
    else:
        raise ValueError("unknown schedule")
    if not (0 < gpu <= wall * 1.05 and 0 < wall < rtt):
        raise ValueError("inconsistent service interval")
    if workers[0].get("avg_rows_per_window") is not None and number(workers[0], "avg_rows_per_window") < 1:
        raise ValueError("fewer than one row per RPC")
    match(bd, "rpc_count", calls)
    for key, v in (("remote_rpc_ms", rtt), ("worker_gpu_ms", gpu), ("worker_wall_ms", wall),
                   ("wire_net_ms", rtt - wall), ("wire_host_ms", rtt - gpu)):
        if key == "wire_host_ms" and v < 0 and key not in sa:
            continue  # Encoder stamps may exceed endpoint wall within the declared timing tolerance.
        match(sa, key, v * calls * scale)
    if not inclusive:
        match(sa, "tokens_per_step", count("total_decode_tokens") / steps)
    for key, v in (("avg_gpu_us", gpu), ("avg_wall_us", wall), ("avg_rtt_us", rtt)):
        match(workers[0], key, v)
    for key, v in (("avg_mac_gpu_us", gpu), ("avg_mac_wall_us", wall),
                   ("avg_wire_rtt_us", rtt), ("avg_net_us", rtt - wall)):
        match(bd, key, v)
    if "hop_overhead_us" in bd:
        match(bd, "hop_overhead_us", max(0.0, wall - gpu))
    # Fail-closed line-rate payload serialization delta beyond the 1-row BF16 echo.
    # Only granted when native decode row width > 1 and metrics.wire payload/link
    # geometry strictly matches topology.model + the first Metal peer link.
    rows_for_payload = None
    if workers[0].get("avg_rows_per_window") is not None:
        rows_for_payload = number(workers[0], "avg_rows_per_window")
    elif "min_decode_rows_per_rpc" in bounds:
        rows_for_payload = bounds["min_decode_rows_per_rpc"]
    payload_extra_us = 0.0
    wire_obj = mt.get("wire") if isinstance(mt.get("wire"), dict) else None
    model_obj = topo.get("model") if isinstance(topo, dict) and isinstance(topo.get("model"), dict) else None
    links_obj = topo.get("links") if isinstance(topo, dict) and isinstance(topo.get("links"), list) else None
    if rows_for_payload is not None and rows_for_payload > 1.0 and wire_obj and model_obj and links_obj:
        w_req = wire_obj.get("request_bytes")
        w_resp = wire_obj.get("response_bytes")
        m_req = model_obj.get("wire_req_bytes")
        m_resp = model_obj.get("wire_resp_bytes")
        w_gbps = _f(wire_obj.get("link_gbps"))
        own_link = next(
            (lk for lk in links_obj if isinstance(lk, dict)
             and (lk.get("to") == first_metal or lk.get("from") == first_metal)),
            None,
        )
        l_gbps = _f(own_link.get("link_gbps")) if isinstance(own_link, dict) else None
        if (type(w_req) is int and type(w_resp) is int and type(m_req) is int and type(m_resp) is int
                and 0 < w_req == m_req <= 65536 and 0 < w_resp == m_resp <= 65536
                and w_gbps is not None and l_gbps is not None and w_gbps >= 1.0
                and math.isclose(w_gbps, l_gbps, rel_tol=1e-6, abs_tol=1e-6)):
            payload_extra_us = (rows_for_payload - 1.0) * (w_req + w_resp) * 8.0 / (w_gbps * 1e9) * 1e6
    return {"wire_us": rtt - wall, "combined_us": max(0.0, rtt - gpu),
            "endpoint_us": max(0.0, wall - gpu), "overlap_queue_us": overlap_queue_us,
            "payload_extra_us": payload_extra_us,
            "accounted_ms": accounted, **bounds}


def rpc_budget(timing: dict[str, float], echo_us: float) -> tuple[dict[str, Any], list[str], str | None]:
    """Apply the two native limits to raw intervals before rounding for display."""
    echo = _f(echo_us)
    if echo is None or echo <= 0:
        raise ValueError("missing positive BF16 row echo")
    payload_extra = _f(timing.get("payload_extra_us")) if "payload_extra_us" in timing else 0.0
    if payload_extra is None or payload_extra < 0 or not math.isfinite(payload_extra):
        raise ValueError("invalid payload_extra_us")
    effective_echo = echo + payload_extra
    network = timing["wire_us"]
    overlap = _f(timing.get("overlap_queue_us")) if "overlap_queue_us" in timing else 0.0
    if overlap is None or overlap < 0 or not math.isfinite(overlap):
        raise ValueError("invalid overlap_queue_us")
    raw_combined = timing["combined_us"]
    combined = max(0.0, raw_combined - overlap)
    endpoint = timing["endpoint_us"]
    network_limit = HARD_WIRE_COALESCE_MAX * effective_echo
    total_limit = WORKER_INVESTIGATE_US + network_limit
    if not all(math.isfinite(x) for x in (network_limit, total_limit, network / effective_echo, combined / effective_echo)):
        raise ValueError("unrepresentable RPC interval")
    failures = []
    if network > network_limit:
        failures.append(f"wire_coalescing_ratio: {network:.6f} us exceeds {network_limit:.6f} us")
    if combined > total_limit:
        failures.append(f"combined_residual_us: {combined:.6f} us exceeds {total_limit:.6f} us")
    review = endpoint > WORKER_INVESTIGATE_US
    fields = dict(
        wire_basis="rpc_minus_endpoint", transport_residual_us=round(network, 6),
        wire_coalescing_ratio=round(network / effective_echo, 3), transport_limit_us=round(network_limit, 6),
        endpoint_non_gpu_us=round(endpoint, 6), worker_host_us=round(endpoint, 2),
        combined_residual_us=round(combined, 6), combined_ratio=round(combined / effective_echo, 6),
        combined_limit_us=round(total_limit, 6), accounted_step_ms=round(timing["accounted_ms"], 6),
        hop_latency_us=round(endpoint, 2), hop_latency_status="investigate" if review else
        ("warn" if endpoint > WORKER_ADVISORY_US else "pass"),
    )
    if payload_extra > 0:
        fields["payload_extra_us"] = round(payload_extra, 6)
    if overlap > 0:
        fields["overlap_queue_us"] = round(overlap, 6)
        fields["raw_combined_residual_us"] = round(raw_combined, 6)
    warning = (f"hop_latency: investigate {endpoint:.6f} us outside the GPU interval "
               f"(threshold {WORKER_INVESTIGATE_US:g} us)") if review else None
    return fields, failures, warning


def concurrency_windows(run: dict[str, Any]) -> tuple[dict, list[str]]:
    """Recompute both throughput ratios from the primary schema-2 streams."""
    from bench.regression_budget import certified_stream_counts

    def require(condition, reason):
        if not condition:
            raise ValueError(reason)

    def positive(row, key):
        value = _f(row[key])
        require(value is not None and value > 0, f"invalid {key}")
        return value

    def rate(row, key, tokens, seconds, rounding):
        # The writer rounds rates to two decimal places, elapsed time to four.
        reported = positive(row, key)
        actual = tokens / seconds
        require(math.isfinite(actual) and actual > 0 and abs(reported * seconds - tokens)
                <= .005001 * (seconds + rounding) + reported * rounding, f"inconsistent {key}")
        return actual

    try:
        mt = run["metrics"]
        c1, stats = mt["c1"], mt["concurrency_stats"]
        rows = mt["concurrency"]
        require(isinstance(rows, list) and isinstance(c1["prompts"], dict), "invalid workload")
        counts = certified_stream_counts(dict(c1=c1, concurrency=rows, context={}))
        require({1, 2, 4, 8} <= counts.keys(), "missing required C=1/2/4/8 window")
        require(set(stats) == {f"c{c}" for c in counts}, "inconsistent telemetry roster")
        bd = mt.get("breakdown", {})
        anatomy = bd.get("step_anatomy", {})
        # A busy lane in a measured interval also establishes ping-pong.
        pingpong = bool(run.get("config", {}).get("pingpong") or anatomy.get("pingpong_min_rows")
                        or anatomy.get("c8_pingpong_calls")
                        or any(s.get("pingpong") or s.get("pingpong_calls")
                               for s in (anatomy, mt.get("afd_stats", {}), bd.get("afd_stats", {}), *stats.values())))
        wall = decode = 0.0
        for prompt in c1["prompts"].values():
            elapsed = positive(prompt, "wall_s")
            first = positive(prompt, "ttft_s")
            span = positive(prompt, "decode_s")
            require(prompt["completion_tokens"] > 1 and abs(elapsed - first - span) <= .000151,
                    "inconsistent C=1 prompt duration")
            wall += elapsed
            decode += span
        out, generated = counts[1]
        require(math.isfinite(wall) and math.isfinite(decode) and wall > decode > 0, "invalid total duration")
        single_wall = out / wall
        require(math.isfinite(single_wall) and single_wall > 0, "invalid end-to-end rate")
        single_decode = rate(c1, "pooled_tok_s", generated, decode, 0)
        result = {"c1": dict(wall_tok_s=round(single_wall, 6), decode_tok_s=round(single_decode, 6))}
        failures = []

        def check_stats(c, duration, reported):
            snap = stats[f"c{c}"]
            tokens, after_first = counts[c]
            require(type(snap["concurrency"]) is int and snap["concurrency"] == c
                    and snap["delta_valid"] is True
                    and abs(positive(snap, "decode_window_s") - duration) < .000051
                    and positive(snap, "agg_tok_s") == reported
                    and type(snap["total_out_tokens"]) is int and snap["total_out_tokens"] == tokens
                    and type(snap["total_decode_tokens"]) is int and snap["total_decode_tokens"] == after_first,
                    f"C={c} telemetry disagrees with the request window")

        check_stats(1, decode, c1["pooled_tok_s"])
        for row in rows:
            c = row["concurrency"]
            tokens, after_first = counts[c]
            require(row["agg_method"] == "wall" and type(row["succeeded"]) is int and row["succeeded"] == c
                    and type(row["total_out_tokens"]) is int and type(row["total_decode_tokens"]) is int
                    and after_first == tokens - c and positive(row, "agg_wall_tok_s") == row["agg_tok_s"],
                    f"inconsistent C={c} batch")
            seconds = positive(row, "wall_s")
            span = positive(row, "decode_window_s")
            require(span <= seconds, f"inverted C={c} clocks")
            check_stats(c, span, row["agg_tok_s"])
            all_rate = rate(row, "agg_tok_s", tokens, seconds, .00005)
            dec_rate = rate(row, "agg_decode_span_tok_s", after_first, span, .00005)
            floor = 1.0 if c == 8 or (c == 2 and pingpong) else .99 if c == 4 else None
            point = result[f"c{c}"] = dict(min_ratio=floor)
            for key, value, single in (("wall", all_rate, single_wall), ("decode", dec_rate, single_decode)):
                multiple = value / single
                require(math.isfinite(multiple) and multiple > 0, "invalid scaling ratio")
                point[key + "_tok_s"] = round(value, 6)
                point[key + "_ratio"] = round(multiple, 6)
                if floor is not None and value < single * floor:
                    failures.append(f"concurrency_scaling: C={c} {key} {value:.6f} vs C=1 {single:.6f} "
                                    f"({multiple:.9f}x below {floor:.2f}x)")
        return result, failures
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        return {}, [f"concurrency_scaling: invalid paired windows ({exc})"]


def check_concurrency_windows(run, verify_stored=True):
    result, failures = concurrency_windows(run)
    if verify_stored and result:
        roofline = run["metrics"].get("roofline")
        stored = roofline.get("scaling") if isinstance(roofline, dict) else None
        if (not isinstance(stored, dict)
                or json.dumps(result, sort_keys=True) != json.dumps(stored, sort_keys=True)):
            failures.append("concurrency_scaling: missing or stale paired scaling report")
    return result, failures


def _check_rpc_budget(mt, timing, hard_fails, soft_warns):
    rf = mt.get("roofline")
    try:
        floors = rf["empirical_floors"]
        reported = rf["pathologies"]
        wire = mt["wire"]
        echo = _f(wire["wire_bf16_echo_us"])
        if (echo is None or echo != _f(floors["wire_bf16_echo_us"]) or wire.get("source") != "measured"
                or wire.get("statistic") != "median" or type(wire.get("echo_pairs")) is not int
                or wire["echo_pairs"] < 4096 or not isinstance(reported, dict)):
            raise ValueError("invalid or inconsistent measured echo")
        fields, failures, warning = rpc_budget(timing, echo)
        hard_fails.extend(failures)
        if ("wire_coalescing_ratio" in floors and
                _f(floors["wire_coalescing_ratio"]) != fields["wire_coalescing_ratio"]):
            hard_fails.append("rpc_timing: conflicting wire ratio in empirical floors")
        for key, expected in fields.items():
            actual = reported.get(key)
            if actual != expected or (isinstance(expected, float) and _f(actual) is None):
                hard_fails.append(f"rpc_timing: missing or inconsistent {key}")
        if warning:
            soft_warns.append(warning)
            if rf.get("status") not in ("warn", "fail"):
                hard_fails.append("hop_latency: worker investigation missing from status")
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        hard_fails.append(f"rpc_timing: {exc}")


def _check_breakdown_and_step_anatomy(
    run: dict[str, Any],
    *,
    mode: str,
    waived: dict[str, float],
    hard_fails: list[str],
    soft_warns: list[str],
) -> None:
    """Reject missing or impossible component intervals."""
    mt = run.get("metrics") if isinstance(run.get("metrics"), dict) else {}
    timing = None
    if mode == "hybrid":
        try:
            timing = native_rpc_intervals(run)
            if timing:
                _check_rpc_budget(mt, timing, hard_fails, soft_warns)
        except ValueError as exc:
            hard_fails.append(f"step_anatomy: {exc}")
    bd = mt.get("breakdown")
    if not isinstance(bd, dict) or not bd:
        hard_fails.append("breakdown: missing required non-empty metrics.breakdown timing object")
        sa = mt.get("step_anatomy") if isinstance(mt.get("step_anatomy"), dict) else None
    else:
        if mode == "standalone":
            timing_keys = ("step_ms", "c1_step_ms", "avg_gpu_us", "avg_wall_us", "decode_step_ms", "prefill_ms")
            valid_timings = 0
            for k in timing_keys:
                if k in bd and bd.get(k) is not None:
                    fv = _f(bd.get(k))
                    if fv is None or fv <= 0.0:
                        hard_fails.append(
                            f"breakdown: standalone metrics.breakdown.{k} must be finite > 0 (got {bd.get(k)!r})"
                        )
                    else:
                        valid_timings += 1
            valid_phases = False
            if "phases" in bd and bd.get("phases") is not None:
                phases = bd.get("phases")
                if not isinstance(phases, dict) or not phases:
                    hard_fails.append("breakdown: standalone metrics.breakdown.phases must be a non-empty object")
                else:
                    bad_phase = False
                    for pk, pv in phases.items():
                        pfv = _f(pv)
                        if pfv is None or pfv <= 0.0:
                            hard_fails.append(
                                f"breakdown: standalone metrics.breakdown.phases.{pk} must be finite > 0 (got {pv!r})"
                            )
                            bad_phase = True
                    valid_phases = not bad_phase
            if valid_timings == 0 and not valid_phases:
                hard_fails.append(
                    "breakdown: standalone metrics.breakdown must contain finite > 0 numeric timing fields or phases"
                )
        else:
            kind = bd.get("kind")
            has_worker_rpc = kind == "worker_rpc" and isinstance(bd.get("workers"), list) and len(bd["workers"]) > 0
            has_step_ms = kind == "step_ms" and ("gpu_us_per_rpc" in bd and bd.get("gpu_us_per_rpc") is not None)
            has_flat_mac = (
                "avg_mac_gpu_us" in bd and bd.get("avg_mac_gpu_us") is not None
                and "avg_mac_wall_us" in bd and bd.get("avg_mac_wall_us") is not None
            )
            if not (has_worker_rpc or has_step_ms or has_flat_mac):
                hard_fails.append(
                    "breakdown: hybrid metrics.breakdown must provide worker_rpc workers[], step_ms, or avg_mac_gpu_us/avg_mac_wall_us timings"
                )
            elif has_worker_rpc:
                for idx, w in enumerate(bd["workers"]):
                    if not isinstance(w, dict) or not w:
                        hard_fails.append(f"breakdown: metrics.breakdown.workers[{idx}] must be a non-empty object")
                        continue
                    nid = w.get("node_id") if w.get("node_id") is not None else w.get("id")
                    if not isinstance(nid, str) or not nid.strip():
                        hard_fails.append(
                            f"breakdown: metrics.breakdown.workers[{idx}] missing non-empty node_id"
                        )
                    for fk in ("avg_gpu_us", "avg_wall_us", "avg_rtt_us"):
                        fv = _f(w.get(fk))
                        if fv is None or fv <= 0.0:
                            hard_fails.append(
                                f"breakdown: metrics.breakdown.workers[{idx}].{fk} must be finite > 0 (got {w.get(fk)!r})"
                            )
            elif has_step_ms:
                gp = _f(bd.get("gpu_us_per_rpc"))
                if gp is None or gp <= 0.0:
                    hard_fails.append(
                        f"breakdown: metrics.breakdown.gpu_us_per_rpc must be finite > 0 (got {bd.get('gpu_us_per_rpc')!r})"
                    )
            elif has_flat_mac:
                for fk in ("avg_mac_gpu_us", "avg_mac_wall_us"):
                    fv = _f(bd.get(fk))
                    if fv is None or fv <= 0.0:
                        hard_fails.append(
                            f"breakdown: metrics.breakdown.{fk} must be finite > 0 (got {bd.get(fk)!r})"
                        )
        sa = bd.get("step_anatomy") if isinstance(bd.get("step_anatomy"), dict) else (
            mt.get("step_anatomy") if isinstance(mt.get("step_anatomy"), dict) else None
        )

    if not isinstance(sa, dict) or not sa:
        hard_fails.append("step_anatomy: missing required metrics.breakdown.step_anatomy")
        return

    c1_step_ms = _f(sa.get("c1_step_ms"))
    if c1_step_ms is None:
        c1_step_ms = _f(sa.get("step_ms"))
    if c1_step_ms is None or c1_step_ms <= 0.0:
        hard_fails.append(f"step_anatomy: step_anatomy.c1_step_ms (or step_ms) must be finite > 0 (got {sa.get('c1_step_ms', sa.get('step_ms'))!r})")

    # Validate every *_ms field in step_anatomy is finite >= 0
    for sk, sv in sa.items():
        if str(sk).endswith("_ms") or "_ms_" in str(sk):
            fv = _f(sv)
            if fv is None or fv < 0.0:
                hard_fails.append(f"step_anatomy: step_anatomy.{sk} must be finite >= 0 (got {sv!r})")

    loc_ms = next(
        (_f(v) for k, v in sa.items() if (k.endswith("_local_ms") or k in ("cuda_ms", "coord_local_ms", "local_ms")) and _f(v) is not None),
        None,
    )
    rpc_ms = next(
        (_f(v) for k, v in sa.items() if ("rpc_ms" in k or k in ("mac_ms", "worker_ms", "remote_ms")) and _f(v) is not None),
        None,
    )
    gpu_ms = next(
        (_f(v) for k, v in sa.items() if ("gpu_ms" in k or k in ("worker_gpu_ms",)) and _f(v) is not None),
        None,
    )

    if mode == "hybrid":
        if loc_ms is None:
            hard_fails.append("step_anatomy: hybrid step_anatomy missing required local timing (*_local_ms / cuda_ms)")
        if rpc_ms is None:
            hard_fails.append("step_anatomy: hybrid step_anatomy missing required remote RPC timing (*rpc_ms / worker_ms)")
        if gpu_ms is None:
            hard_fails.append("step_anatomy: hybrid step_anatomy missing required worker GPU timing (*gpu_ms)")
        if (
            c1_step_ms is not None
            and c1_step_ms > 0.0
            and loc_ms is not None
            and rpc_ms is not None
            and (loc_ms + rpc_ms) <= 0.0
        ):
            hard_fails.append(
                f"step_anatomy: hybrid step_anatomy local({loc_ms:.2f}) + rpc({rpc_ms:.2f}) <= 0.0 ms while c1_step_ms={c1_step_ms:.2f} ms (impossible zero sum)"
            )
    else:
        comp_vals = [
            float(fv)
            for k, v in sa.items()
            if (str(k) not in ("c1_step_ms", "step_ms"))
            and (str(k).endswith("_ms") or "_ms_" in str(k))
            for fv in (_f(v),)
            if fv is not None and fv >= 0.0
        ]
        if not comp_vals:
            hard_fails.append("step_anatomy: standalone step_anatomy missing required component timing (*_ms)")
        elif c1_step_ms is not None and c1_step_ms > 0.0:
            standalone_sum = sum(comp_vals)
            if standalone_sum <= 0.0:
                hard_fails.append(
                    f"step_anatomy: standalone step_anatomy component timings sum to 0.0 ms while step_ms={c1_step_ms:.2f} ms (impossible zero sum)"
                )
            elif abs(standalone_sum - c1_step_ms) / c1_step_ms > 0.20:
                soft_warns.append(
                    f"step_anatomy: standalone component sum ({standalone_sum:.2f} ms) diverges >20% from step_ms={c1_step_ms:.2f} ms"
                )

    if loc_ms is not None and loc_ms < 0.0:
        hard_fails.append(f"step_anatomy: local_ms={loc_ms:.2f} < 0 (impossible arithmetic)")
    if gpu_ms is not None and rpc_ms is not None and rpc_ms >= 0.0 and gpu_ms > rpc_ms * 1.05:
        hard_fails.append(f"step_anatomy: gpu_ms={gpu_ms:.2f} > rpc_ms={rpc_ms:.2f} * 1.05")
    if c1_step_ms is not None and c1_step_ms > 0.0 and loc_ms is not None and rpc_ms is not None:
        comp_sum = timing["accounted_ms"] if timing else loc_ms + rpc_ms
        if comp_sum > 0.0 and abs(comp_sum - c1_step_ms) / c1_step_ms > 0.20:
            soft_warns.append(
                f"step_anatomy: accounted time {comp_sum:.2f} ms diverges >20% from c1_step_ms={c1_step_ms:.2f} ms"
            )


def _spec_str_enabled(raw: Any) -> bool:
    if not isinstance(raw, str):
        return False
    s = raw.strip()
    if not s:
        return False
    if _DRAFTER_DISABLED_RX.match(s):
        return False
    return True


def _drafter_field_declared(raw: Any) -> bool:
    if raw is None:
        return False
    if isinstance(raw, bool):
        return True
    if isinstance(raw, str):
        return bool(raw.strip())
    if isinstance(raw, dict):
        return bool(raw)
    return False


def _drafter_field_enabled(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return _spec_str_enabled(raw)
    if isinstance(raw, dict):
        if "enabled" in raw and isinstance(raw.get("enabled"), bool):
            return bool(raw["enabled"])
        if "name" in raw and isinstance(raw.get("name"), str):
            return _spec_str_enabled(raw["name"])
        return bool(raw)
    return False


def inspect_drafter_config(data: dict[str, Any]) -> dict[str, Any]:
    """Inspect drafter declarations and extract ON/OFF comparisons across all receipt schemas.

    Recognizes:
      - Legacy hybrid: `c1.drafter_on_tok_s` / `c1.drafter_off_tok_s`, `metrics.drafter.{on_tok_s,off_tok_s}`,
        `parity.undrafted_tok_s`
      - Qwen4 & standalone baselines: `c1.pooled_tok_s` vs `c1.undrafted_pooled_tok_s` (bundled MTP/Copy-Drafter),
        plus `metrics.opt_in_drafter.c1.pooled_tok_s` vs `undrafted_pooled_tok_s` AND vs bundled `c1.pooled_tok_s`.
    """
    mt = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    eng = data.get("engine") if isinstance(data.get("engine"), dict) else {}
    c1 = mt.get("c1") if isinstance(mt.get("c1"), dict) else {}
    par = mt.get("parity") if isinstance(mt.get("parity"), dict) else {}
    raw_mt_drafter = mt.get("drafter")
    drafter_obj = raw_mt_drafter if isinstance(raw_mt_drafter, dict) else {}
    raw_opt_in = mt.get("opt_in_drafter")
    opt_in_schema_error: str | None = None
    if raw_opt_in is not None and not isinstance(raw_opt_in, dict):
        opt_in_schema_error = (
            f"schema: metrics.opt_in_drafter must be a JSON object when present (got {type(raw_opt_in).__name__})"
        )
    opt_in = raw_opt_in if isinstance(raw_opt_in, dict) else {}

    decl_sources = (
        cfg.get("copy_drafter"),
        cfg.get("speculative_decoding"),
        cfg.get("drafter"),
        eng.get("speculative_decoding"),
        eng.get("drafter"),
        raw_mt_drafter,
        data.get("drafter"),
    )
    has_explicit_decl = any(_drafter_field_declared(v) for v in decl_sources)

    bundled_claimed = bool(
        any(_drafter_field_enabled(v) for v in decl_sources)
        or ("drafter_on_tok_s" in c1)
        or ("drafter_off_tok_s" in c1)
        or ("undrafted_pooled_tok_s" in c1)
        or ("mtp_on_vs_off_exact" in par)
        or ("copy_drafter_on_vs_off_exact" in par)
        or (par.get("exact_vs_undrafted") is True)
        or (c1.get("exact_vs_undrafted") is True)
    )
    opt_in_claimed = (raw_opt_in is not None) or ("dflash2_on_vs_off_exact" in par)
    drafter_claimed = bundled_claimed or opt_in_claimed
    drafter_declared = has_explicit_decl or drafter_claimed

    pairs: list[dict[str, Any]] = []

    # 1a. Legacy explicit c1.drafter_on_tok_s / c1.drafter_off_tok_s (or parity.undrafted_tok_s)
    c1_d_on = _f(c1.get("drafter_on_tok_s"))
    c1_d_off = _f(c1.get("drafter_off_tok_s"))
    if c1_d_off is None:
        c1_d_off = _f(par.get("undrafted_tok_s"))
    if c1_d_on is not None and c1_d_off is not None:
        pairs.append({"label": "bundled_drafter", "kind": "on_vs_off", "on_tok_s": c1_d_on, "off_tok_s": c1_d_off})

    # 1b. Explicit metrics.drafter.{on_tok_s, off_tok_s} (checked independently; NEVER suppresses other pairs)
    mt_d_on = _f(drafter_obj.get("on_tok_s"))
    mt_d_off = _f(drafter_obj.get("off_tok_s"))
    if mt_d_off is None and mt_d_on is not None:
        mt_d_off = _f(par.get("undrafted_tok_s"))
    if mt_d_on is not None and mt_d_off is not None:
        pairs.append({
            "label": "bundled_drafter:metrics.drafter",
            "kind": "on_vs_off",
            "on_tok_s": mt_d_on,
            "off_tok_s": mt_d_off,
        })

    # 2. Qwen4 & standalone baseline fields: c1.pooled_tok_s (ON) vs c1.undrafted_pooled_tok_s (OFF)
    #    ALWAYS checked when present — NEVER suppressed by metrics.drafter or legacy drafter_on/off!
    q_on = _f(c1.get("pooled_tok_s"))
    q_off = _f(c1.get("undrafted_pooled_tok_s"))
    if q_on is not None and q_off is not None:
        pairs.append({
            "label": "bundled_drafter:pooled" if pairs else "bundled_drafter",
            "kind": "on_vs_off",
            "on_tok_s": q_on,
            "off_tok_s": q_off,
        })

    leg_on = c1_d_on if c1_d_on is not None else mt_d_on
    leg_off = c1_d_off if c1_d_off is not None else mt_d_off

    # 3. Opt-in drafter (e.g. Qwen4 DFlash2)
    if opt_in:
        opt_name = str(opt_in.get("id") or opt_in.get("name") or "opt_in_drafter")
        opt_c1 = opt_in.get("c1") if isinstance(opt_in.get("c1"), dict) else {}
        opt_on = _f(opt_c1.get("pooled_tok_s"))
        if opt_on is None:
            opt_on = _f(opt_c1.get("drafter_on_tok_s"))
        opt_off = _f(opt_c1.get("undrafted_pooled_tok_s"))
        if opt_off is None:
            opt_off = _f(c1.get("undrafted_pooled_tok_s"))
        if opt_off is None:
            opt_off = leg_off
        if opt_on is not None and opt_off is not None:
            pairs.append({"label": f"opt_in:{opt_name}", "kind": "on_vs_off", "on_tok_s": opt_on, "off_tok_s": opt_off})
        bundled_on = leg_on if leg_on is not None else _f(c1.get("pooled_tok_s"))
        if opt_on is not None and bundled_on is not None:
            pairs.append({
                "label": f"opt_in:{opt_name}_vs_bundled",
                "kind": "opt_in_vs_bundled",
                "on_tok_s": opt_on,
                "off_tok_s": bundled_on,
            })

    return {
        "pairs": pairs,
        "drafter_claimed": drafter_claimed,
        "drafter_declared": drafter_declared,
        "bundled_claimed": bundled_claimed,
        "opt_in_claimed": opt_in_claimed,
        "opt_in_schema_error": opt_in_schema_error,
    }


def extract_drafter_comparisons(data: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    """Compatibility wrapper returning `(pairs, drafter_claimed)`."""
    info = inspect_drafter_config(data)
    return info["pairs"], bool(info["drafter_claimed"])


def _check_drafter_net(
    data: dict[str, Any],
    *,
    waived: dict[str, float],
    hard_fails: list[str],
    soft_warns: list[str],
) -> None:
    info = inspect_drafter_config(data)
    pairs = info["pairs"]
    drafter_claimed = info["drafter_claimed"]
    drafter_declared = info["drafter_declared"]
    bundled_claimed = info["bundled_claimed"]
    if info.get("opt_in_schema_error"):
        hard_fails.append(str(info["opt_in_schema_error"]))

    if not drafter_declared:
        hard_fails.append(
            "drafter_net: receipt must explicitly declare drafter status (e.g. config.speculative_decoding='none'|'off', config.copy_drafter=false, engine.speculative_decoding, or metrics.drafter)"
        )
        return

    on_vs_off_pairs = [p for p in pairs if p["kind"] == "on_vs_off"]
    if drafter_claimed and not on_vs_off_pairs:
        hard_fails.append(
            "drafter_net: drafter is enabled/claimed but missing ON/OFF throughput pair (drafter_on_tok_s/drafter_off_tok_s or pooled_tok_s/undrafted_pooled_tok_s)"
        )
        return
    if bundled_claimed and not any(
        p["label"].startswith("bundled_drafter") and p["kind"] == "on_vs_off" for p in pairs
    ):
        hard_fails.append(
            "drafter_net: bundled drafter is enabled/claimed but missing bundled ON/OFF throughput pair (drafter_on_tok_s/drafter_off_tok_s or pooled_tok_s/undrafted_pooled_tok_s)"
        )
    mt = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    if isinstance(mt.get("opt_in_drafter"), dict):
        if not mt["opt_in_drafter"]:
            hard_fails.append("drafter_net: metrics.opt_in_drafter must not be empty when present")
        else:
            has_opt_on_off = any(p["kind"] == "on_vs_off" and p["label"].startswith("opt_in:") for p in pairs)
            if not has_opt_on_off:
                hard_fails.append(
                    "drafter_net: metrics.opt_in_drafter is present but missing opt_in_drafter.c1.pooled_tok_s / undrafted_pooled_tok_s"
                )

    for p in pairs:
        on_v = float(p["on_tok_s"])
        off_v = float(p["off_tok_s"])
        lbl = str(p["label"])
        if on_v <= 0.0 or off_v <= 0.0:
            hard_fails.append(f"drafter_net: {lbl} has non-positive throughput (on={on_v}, off={off_v})")
            continue
        ratio = on_v / off_v
        gap_ratio = off_v / on_v
        if p["kind"] == "opt_in_vs_bundled":
            if on_v < off_v:
                if not _waiver_covers(waived, ("drafter_net",), gap_ratio=gap_ratio):
                    hard_fails.append(
                        f"drafter_net: {lbl} opt-in ({on_v:.2f} tok/s) is slower than bundled ({off_v:.2f} tok/s, {(ratio - 1.0) * 100.0:+.1f}%)"
                    )
        else:
            if ratio < HARD_DRAFTER_SLOWDOWN_MAX:
                if not _waiver_covers(waived, ("drafter_net",), gap_ratio=gap_ratio):
                    hard_fails.append(
                        f"drafter_net: {lbl} ON {on_v:.2f} vs OFF {off_v:.2f} tok/s ({(ratio - 1.0) * 100.0:+.1f}%, gap={gap_ratio:.2f}x)"
                    )
            elif ratio < SOFT_DRAFTER_SLOWDOWN_MAX:
                if not _waiver_covers(waived, ("drafter_net",), gap_ratio=gap_ratio):
                    soft_warns.append(
                        f"drafter_net: {lbl} ON {on_v:.2f} vs OFF {off_v:.2f} tok/s ({(ratio - 1.0) * 100.0:+.1f}%)"
                    )


def validate_receipt_data(
    data: Any,
    *,
    raw_text: str | None = None,
    name: str = "<receipt>",
    mode: str = "auto",
    now_utc: datetime | None = None,
    is_anchor: bool | None = None,
    rel_path: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    hard_fails: list[str] = []
    soft_warns: list[str] = []
    now = now_utc or datetime.now(timezone.utc)

    if not isinstance(data, dict):
        return {
            "name": name,
            "id": None,
            "mode": mode,
            "anchor": True if is_anchor is None else bool(is_anchor),
            "ok": False,
            "exit_code": 1,
            "hard_fails": [f"schema: receipt root must be a JSON object (got {type(data).__name__})"],
            "soft_warns": [],
            "waivers": [],
            "failing_gates": ["schema"],
            "warning_gates": [],
        }

    try:
        data = unpack(data)
    except ValueError as exc:
        return {"name": name, "id": data.get("id"), "mode": mode, "anchor": True, "ok": False,
                "exit_code": 1, "hard_fails": [f"invalid_json: {exc}"], "soft_warns": [], "waivers": [],
                "failing_gates": ["invalid_json"], "warning_gates": []}

    # Resolve hybrid vs standalone mode
    rig_raw = data.get("rig") if isinstance(data.get("rig"), dict) else {}
    if mode == "auto":
        if data.get("schema") == STANDALONE_BASELINE_SCHEMA or str(rig_raw.get("mode") or "").lower().startswith("standalone"):
            resolved_mode = "standalone"
        else:
            resolved_mode = "hybrid"
    elif mode in ("hybrid", "standalone"):
        resolved_mode = mode
    else:
        raise ValueError(f"Unsupported validation mode {mode!r}; expected 'auto', 'hybrid', or 'standalone'")

    if is_anchor is not None:
        anchor_flag = bool(is_anchor)
        anchor_err = None
    else:
        anchor_flag, anchor_err = resolve_anchor_status(data, rel_path=rel_path, repo_root=repo_root)
    if anchor_err:
        hard_fails.append(anchor_err)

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
    expected_schema = STANDALONE_BASELINE_SCHEMA if resolved_mode == "standalone" else BENCHMARK_SCHEMA
    if data.get("schema") != expected_schema:
        hard_fails.append(f"schema: expected {expected_schema!r}, got {data.get('schema')!r}")
    req_top = ("id", "rig", "model", "engine", "metrics") if resolved_mode == "standalone" else ("id", "rig", "topology", "config", "metrics")
    for key in req_top:
        if not isinstance(data.get(key), (dict, str)) or not data.get(key):
            hard_fails.append(f"schema: missing required top-level field '{key}'")
    if "anchor" in data and not isinstance(data.get("anchor"), bool):
        hard_fails.append(f"schema: 'anchor' must be bool (got {type(data.get('anchor')).__name__})")
    for fp_err in check_receipt_fingerprint_consistency(data):
        hard_fails.append(f"kernel_fingerprint: {fp_err}")

    rig = data.get("rig") if isinstance(data.get("rig"), dict) else {}
    topo = data.get("topology") if isinstance(data.get("topology"), dict) else {}
    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    eng = data.get("engine") if isinstance(data.get("engine"), dict) else {}
    mt = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}

    nodes = topo.get("nodes") if isinstance(topo.get("nodes"), list) else []
    if resolved_mode == "hybrid":
        if not nodes:
            hard_fails.append("schema: topology.nodes must be a non-empty list")
    else:
        rig_nodes = rig.get("nodes") if isinstance(rig.get("nodes"), list) else []
        if not rig_nodes:
            hard_fails.append("schema: standalone baseline rig.nodes must be a non-empty list")

    c1 = mt.get("c1") if isinstance(mt.get("c1"), dict) else {}
    c1_tps = _f(c1.get("pooled_tok_s"))
    if c1_tps is None:
        c1_tps = _f(c1.get("mean_tok_s"))
    if c1_tps is None or c1_tps <= 0.0:
        hard_fails.append("schema: metrics.c1.pooled_tok_s must be a finite positive number")

    # 2b. Fail-closed provenance, thinking mode, and SIM host real-BW upper bound
    receipt_ts = _check_provenance(data, mode=resolved_mode, now_utc=now, hard_fails=hard_fails)
    _check_thinking_mode(data, hard_fails)
    _check_sim_host_bw_upper_bound(data, hard_fails)

    # 3. Zero swap growth & zero Metal reserve overflows (non-waivable, rejects NaN/Inf/negative)
    mem = mt.get("memory") if isinstance(mt.get("memory"), dict) else {}
    mem_nodes = mem.get("nodes") if isinstance(mem.get("nodes"), list) else []
    if resolved_mode == "hybrid":
        if not mem_nodes:
            hard_fails.append("schema: metrics.memory.nodes must be a non-empty list")
        if "swap_mb" not in mem or mem.get("swap_mb") is None:
            hard_fails.append("swap_mb: metrics.memory.swap_mb is required")
        else:
            swap_val = _f(mem.get("swap_mb"))
            if swap_val is None or swap_val < 0.0 or swap_val > 0.0:
                hard_fails.append(f"swap_mb: metrics.memory.swap_mb must be finite 0.0 (got {mem.get('swap_mb')!r})")
    else:
        # Standalone mode: require explicit swap_mb or mac_swap_used_mb == 0.0 and valid memory telemetry
        if "swap_mb" in mem and mem.get("swap_mb") is not None:
            swap_val = _f(mem.get("swap_mb"))
            if swap_val is None or swap_val != 0.0:
                hard_fails.append(f"swap_mb: metrics.memory.swap_mb must be finite 0.0 (got {mem.get('swap_mb')!r})")
        elif "mac_swap_used_mb" in mem and mem.get("mac_swap_used_mb") is not None:
            swap_val = _f(mem.get("mac_swap_used_mb"))
            if swap_val is None or swap_val != 0.0:
                hard_fails.append(f"swap_mb: metrics.memory.mac_swap_used_mb must be finite 0.0 (got {mem.get('mac_swap_used_mb')!r})")
        else:
            hard_fails.append("swap_mb: standalone baseline must record metrics.memory.swap_mb or mac_swap_used_mb == 0.0")

        # Validate standalone flat peak vs cap_gib when nodes[] is absent
        if not mem_nodes:
            flat_peak = next(
                (_f(mem.get(k)) for k in ("mac_wired_peak_gib", "mac_total_approx_gib", "mac_phys_footprint_peak_gb") if mem.get(k) is not None),
                None,
            )
            flat_cap = _f(mem.get("cap_gib"))
            if flat_peak is None or flat_peak <= 0.0:
                hard_fails.append("schema: standalone baseline metrics.memory must record peak memory or memory.nodes[]")
            elif flat_cap is not None and flat_cap > 0.0 and flat_peak > flat_cap + 1e-6:
                hard_fails.append(f"memory_cap_gib: standalone peak={flat_peak:.2f} GiB > cap_gib={flat_cap:.2f} GiB")

    sys_swap_val: float | None = None
    if "system_swap_used_mb" in mem and mem.get("system_swap_used_mb") is not None:
        sys_swap_val = _f(mem.get("system_swap_used_mb"))
        if sys_swap_val is None or sys_swap_val < 0.0:
            hard_fails.append(
                f"swap_mb: metrics.memory.system_swap_used_mb must be finite >= 0.0 (got {mem.get('system_swap_used_mb')!r})"
            )

    swap_delta_val: float | None = None
    if "swap_delta_mb" in mem and mem.get("swap_delta_mb") is not None:
        swap_delta_val = _f(mem.get("swap_delta_mb"))
        if swap_delta_val is None or swap_delta_val < 0.0 or swap_delta_val > 0.0:
            hard_fails.append(
                f"swap_mb: metrics.memory.swap_delta_mb must be finite 0.0 (got {mem.get('swap_delta_mb')!r})"
            )

    for skey, raw_sv in mem.items():
        if skey in ("swap_mb", "swap_delta_mb", "system_swap_used_mb") or "swap" not in str(skey).lower() or raw_sv is None:
            continue
        if resolved_mode == "standalone" and skey == "mac_swap_used_mb":
            continue
        sv = _f(raw_sv)
        if sv is None or sv < 0.0 or sv > 0.0:
            hard_fails.append(f"swap_mb: metrics.memory.{skey} must be finite 0.0 (got {raw_sv!r})")

    # Cross-check afd_stats*.worker_info.swap_used_mb against metrics.memory
    wi_swaps: list[tuple[str, float]] = []
    for mk, mv in mt.items():
        if not (str(mk) == "afd_stats" or str(mk).startswith("afd_stats_")):
            continue
        if not isinstance(mv, dict):
            continue
        wi = mv.get("worker_info")
        if not isinstance(wi, dict) or "swap_used_mb" not in wi or wi.get("swap_used_mb") is None:
            continue
        wsv = _f(wi.get("swap_used_mb"))
        if wsv is None or wsv < 0.0:
            hard_fails.append(f"swap_mb: metrics.{mk}.worker_info.swap_used_mb must be finite >= 0.0 (got {wi.get('swap_used_mb')!r})")
        else:
            wi_swaps.append((str(mk), wsv))

    if wi_swaps:
        wi_vals = [v for _, v in wi_swaps]
        wi_min, wi_max = min(wi_vals), max(wi_vals)
        if wi_max - wi_min > 0.1:
            hard_fails.append(
                f"swap_mb: worker_info.swap_used_mb grew during benchmark ({wi_min:.2f} -> {wi_max:.2f} MB across {[k for k, _ in wi_swaps]})"
            )
        if wi_max > 0.0:
            if swap_delta_val is None or swap_delta_val != 0.0:
                hard_fails.append(
                    f"swap_mb: non-zero worker_info.swap_used_mb ({wi_max:.2f} MB) requires explicit metrics.memory.swap_delta_mb == 0.0"
                )
            if sys_swap_val is None:
                hard_fails.append(
                    f"swap_mb: non-zero worker_info.swap_used_mb ({wi_max:.2f} MB) requires truthful metrics.memory.system_swap_used_mb matching worker_info"
                )
            elif abs(sys_swap_val - wi_max) > 0.1:
                hard_fails.append(
                    f"swap_mb: metrics.memory.system_swap_used_mb ({sys_swap_val:.2f} MB) != worker_info.swap_used_mb ({wi_max:.2f} MB)"
                )
    elif sys_swap_val is not None and sys_swap_val > 0.0:
        if swap_delta_val is None or swap_delta_val != 0.0:
            hard_fails.append(
                f"swap_mb: non-zero system_swap_used_mb ({sys_swap_val:.2f} MB) requires explicit metrics.memory.swap_delta_mb == 0.0"
            )

    topo_by_id = {
        str(tn.get("id") or ""): tn for tn in nodes if isinstance(tn, dict) and tn.get("id")
    }
    topo_by_kind: dict[str, list[dict[str, Any]]] = {}
    for tn in nodes:
        if isinstance(tn, dict):
            tk = str(tn.get("kind") or "").lower()
            topo_by_kind.setdefault(tk, []).append(tn)

    for mn in mem_nodes:
        if not isinstance(mn, dict):
            continue
        nid = str(mn.get("node_id") or mn.get("kind") or "node")
        tn_match = topo_by_id.get(str(mn.get("node_id") or ""))
        if tn_match is None:
            mk = str(mn.get("kind") or "").lower()
            same_kind = topo_by_kind.get(mk, [])
            if len(same_kind) == 1:
                tn_match = same_kind[0]
        raw_gpus = tn_match.get("gpus") if isinstance(tn_match, dict) else None
        gpus_f = _f(raw_gpus)
        node_gpus = int(gpus_f) if (gpus_f is not None and gpus_f >= 1 and float(int(gpus_f)) == gpus_f) else None
        for skey, raw_sv in mn.items():
            if "swap" in str(skey).lower() and raw_sv is not None:
                if skey == "system_swap_used_mb":
                    sv = _f(raw_sv)
                    if sv is None or sv < 0.0:
                        hard_fails.append(f"swap_mb: node {nid}.{skey} must be finite >= 0.0 (got {raw_sv!r})")
                    continue
                sv = _f(raw_sv)
                if sv is None or sv < 0.0 or sv > 0.0:
                    hard_fails.append(f"swap_mb: node {nid}.{skey} must be finite 0.0 (got {raw_sv!r})")
        for mkey in ("used_gib", "peak_gib"):
            if mkey in mn and mn.get(mkey) is not None:
                mv = _f(mn.get(mkey))
                if mv is None or mv < 0.0:
                    hard_fails.append(f"schema: node {nid}.{mkey} must be finite >= 0 (got {mn.get(mkey)!r})")
        peak_v = _f(mn.get("peak_gib"))
        cap_v = _f(mn.get("cap_gib"))
        lim_v = _f(mn.get("limit_gib"))
        if peak_v is not None and cap_v is not None and cap_v > 0.0 and peak_v > cap_v + 1e-6:
            hard_fails.append(
                f"memory_cap_gib: node {nid} peak_gib={peak_v:.2f} GiB > cap_gib={cap_v:.2f} GiB"
            )
        if peak_v is not None and lim_v is not None and lim_v > 0.0 and peak_v > lim_v + 1e-6:
            hard_fails.append(
                f"memory_cap_gib: node {nid} peak_gib={peak_v:.2f} GiB > limit_gib={lim_v:.2f} GiB"
            )
        has_per_gpu = "per_gpu_peak_gib" in mn and mn.get("per_gpu_peak_gib") is not None
        per_gpu_peaks = mn.get("per_gpu_peak_gib")
        if not has_per_gpu:
            if node_gpus is not None and node_gpus > 1:
                hard_fails.append(
                    f"schema: multi-GPU node {nid} ({node_gpus} GPUs) must record per_gpu_peak_gib list"
                )
        elif not isinstance(per_gpu_peaks, list) or not per_gpu_peaks:
            hard_fails.append(
                f"schema: node {nid}.per_gpu_peak_gib must be a non-empty list (got {per_gpu_peaks!r})"
            )
        else:
            if node_gpus is not None and node_gpus >= 1 and len(per_gpu_peaks) != node_gpus:
                hard_fails.append(
                    f"schema: node {nid}.per_gpu_peak_gib length {len(per_gpu_peaks)} != gpus={node_gpus}"
                )
            rank_vals: list[float] = []
            for ridx, raw_rp in enumerate(per_gpu_peaks):
                rpv = _f(raw_rp)
                if rpv is None or rpv < 0.0:
                    hard_fails.append(
                        f"schema: node {nid}.per_gpu_peak_gib[{ridx}] must be finite >= 0 (got {raw_rp!r})"
                    )
                else:
                    rank_vals.append(rpv)
            if rank_vals:
                if len(rank_vals) == len(per_gpu_peaks) and peak_v is not None:
                    rank_sum = sum(rank_vals)
                    sum_tol = max(0.5, 0.02 * peak_v)
                    if abs(rank_sum - peak_v) > sum_tol:
                        hard_fails.append(
                            f"memory_cap_gib: node {nid} sum(per_gpu_peak_gib)={rank_sum:.2f} GiB disagrees with peak_gib={peak_v:.2f} GiB (tol {sum_tol:.2f} GiB)"
                        )
                max_rank_v = max(rank_vals)
                n_ranks = node_gpus if (node_gpus is not None and node_gpus >= 1) else len(per_gpu_peaks)
                if cap_v is not None and cap_v > 0.0:
                    per_rank_cap = cap_v / float(n_ranks)
                    if max_rank_v > per_rank_cap + 1e-6:
                        hard_fails.append(
                            f"memory_cap_gib: node {nid} max(per_gpu_peak_gib)={max_rank_v:.2f} GiB > cap_gib/{n_ranks}={per_rank_cap:.2f} GiB"
                        )
                if lim_v is not None and lim_v > 0.0:
                    per_rank_lim = lim_v / float(n_ranks)
                    if max_rank_v > per_rank_lim + 1e-6:
                        hard_fails.append(
                            f"memory_cap_gib: node {nid} max(per_gpu_peak_gib)={max_rank_v:.2f} GiB > limit_gib/{n_ranks}={per_rank_lim:.2f} GiB"
                        )

    if resolved_mode == "hybrid":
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
    else:
        # Standalone mode: check reserve_overflows/max_mid_pass_growth_bytes if present (must be 0)
        if "reserve_overflows" in mem and mem.get("reserve_overflows") is not None:
            overflows = _f(mem.get("reserve_overflows"))
            if overflows is None or overflows != 0.0:
                hard_fails.append(f"reserve_overflows: must be finite 0 (got {mem.get('reserve_overflows')!r})")
        if "max_mid_pass_growth_bytes" in mem and mem.get("max_mid_pass_growth_bytes") is not None:
            growth = _f(mem.get("max_mid_pass_growth_bytes"))
            if growth is None or growth != 0.0:
                hard_fails.append(f"reserve_overflows: max_mid_pass_growth_bytes must be finite 0 (got {mem.get('max_mid_pass_growth_bytes')!r})")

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

    # 4b. Cross-check embedded live /afd_stats against hard memory, placement & reserve-overflow guards
    embedded_stats_candidates: list[tuple[str, dict[str, Any]]] = []
    for spath, sobj in (
        ("metrics.afd_stats", mt.get("afd_stats")),
        ("metrics.afd_stats_c1", mt.get("afd_stats_c1")),
        ("metrics.breakdown.afd_stats", (mt.get("breakdown") or {}).get("afd_stats") if isinstance(mt.get("breakdown"), dict) else None),
        ("afd_stats", data.get("afd_stats")),
    ):
        if isinstance(sobj, dict) and sobj:
            embedded_stats_candidates.append((spath, sobj))

    declared_local_layers_set: set[int] = set()
    for cand_k in (
        cfg.get("local_layers"),
        (topo.get("placement") or {}).get("local_layers") if isinstance(topo.get("placement"), dict) else None,
        (topo.get("placement") or {}).get("local_moe_layers") if isinstance(topo.get("placement"), dict) else None,
        cfg.get("local_moe_layers"),
    ):
        fk = _f(cand_k)
        if fk is not None and fk >= 0.0:
            declared_local_layers_set.add(int(fk))
    # Also accept the exact layer count implied by local_layer_mask (e.g. Inkling-2 mask="0-16" -> 17)
    raw_mask = cfg.get("local_layer_mask") or (
        (topo.get("placement") or {}).get("local_layer_mask") if isinstance(topo.get("placement"), dict) else None
    )
    if isinstance(raw_mask, str) and raw_mask.strip():
        mask_idxs: set[int] = set()
        mask_ok = True
        for part in raw_mask.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                ab = part.split("-", 1)
                if ab[0].strip().isdigit() and ab[1].strip().isdigit():
                    a_i, b_i = int(ab[0].strip()), int(ab[1].strip())
                    if a_i <= b_i:
                        mask_idxs.update(range(a_i, b_i + 1))
                        continue
                mask_ok = False
            elif part.isdigit():
                mask_idxs.add(int(part))
            else:
                mask_ok = False
        if mask_ok and mask_idxs:
            declared_local_layers_set.add(len(mask_idxs))
    # For hybrid non-MoE+MoE backbones (e.g. Nemotron Mamba-2+GQA+40 LatentMoE), afd_stats.local_layers
    # counts local MoE layers (moe_layers - remote_layers) while config.local_layers is the backbone K index.
    pl_layers = (topo.get("placement") or {}).get("layers") if isinstance(topo.get("placement"), dict) else None
    declared_remote_layers: int | None = None
    if isinstance(pl_layers, list) and pl_layers:
        def _is_remote_layer(entry: Any) -> bool:
            if not isinstance(entry, dict):
                return False
            if "local_complete" in entry:
                return not bool(entry.get("local_complete"))
            exp = entry.get("experts")
            attn = entry.get("attention_node")
            if isinstance(exp, dict) and exp and attn is not None:
                return any(str(k) != str(attn) for k in exp.keys())
            return False

        declared_remote_layers = sum(1 for x in pl_layers if _is_remote_layer(x))
    elif isinstance(cfg, dict) and _f(cfg.get("remote_layers")) is not None:
        declared_remote_layers = int(_f(cfg.get("remote_layers")))
    if declared_remote_layers is not None:
        tm = topo.get("model") if isinstance(topo.get("model"), dict) else {}
        tm_feats = tm.get("features") if isinstance(tm.get("features"), dict) else {}
        moe_layers_f = _f(tm.get("moe_layers")) or _f(tm_feats.get("moe_layers"))
        if moe_layers_f is not None and int(moe_layers_f) >= declared_remote_layers:
            declared_local_layers_set.add(int(moe_layers_f) - declared_remote_layers)

    cuda_sim_per_rank_caps: list[tuple[str, float]] = []
    for tn in nodes:
        if not isinstance(tn, dict) or str(tn.get("kind") or "").lower() != "cuda":
            continue
        sim = tn.get("simulated")
        if not isinstance(sim, dict):
            continue
        cap = _f(sim.get("per_gpu_cap_gib"))
        if cap is None:
            tot_cap = _f(sim.get("cap_gib"))
            gpus_f = _f(tn.get("gpus"))
            n_g = int(gpus_f) if (gpus_f is not None and gpus_f >= 1) else 1
            if tot_cap is not None and tot_cap > 0.0:
                cap = tot_cap / float(n_g)
        if cap is not None and cap > 0.0:
            cuda_sim_per_rank_caps.append((str(tn.get("id") or "cuda"), cap))
    if not cuda_sim_per_rank_caps and isinstance(rig_sim, dict) and rig_sim.get("cap_gib") is not None:
        sim_desc = f"{rig_sim.get('target') or ''} {rig_sim.get('host_device') or ''} {rig_sim.get('kind') or ''}".lower()
        is_metal_sim = any(
            tok in sim_desc for tok in ("mac", "studio", "apple", "metal", "m1", "m2", "m3", "m4", "m5", "ultra")
        ) and not any(tok in sim_desc for tok in ("rtx", "gb10", "spark", "cuda", "blackwell", "5090", "6000"))
        if not is_metal_sim:
            coord_nodes = [n for n in nodes if isinstance(n, dict) and str(n.get("kind") or "").lower() == "cuda"]
            gpus_f = _f(coord_nodes[0].get("gpus")) if coord_nodes else None
            n_g = int(gpus_f) if (gpus_f is not None and gpus_f >= 1) else 1
            cap = _f(rig_sim.get("per_gpu_cap_gib"))
            if cap is None:
                tot_cap = _f(rig_sim.get("cap_gib"))
                if tot_cap is not None and tot_cap > 0.0:
                    cap = tot_cap / float(n_g)
            if cap is not None and cap > 0.0:
                cuda_sim_per_rank_caps.append(("rig.simulated", cap))

    for spath, sobj in embedded_stats_candidates:
        mh = sobj.get("mac_health") if isinstance(sobj.get("mac_health"), dict) else {}
        if "mac_reserve_overflows" in sobj or "reserve_overflows" in mh:
            live_ovf_raw = sobj["mac_reserve_overflows"] if "mac_reserve_overflows" in sobj else mh.get("reserve_overflows")
            live_ovf = _f(live_ovf_raw)
            if live_ovf is None or live_ovf != 0.0:
                hard_fails.append(
                    f"embedded_afd_stats: {spath}.mac_reserve_overflows must be finite 0 (got {live_ovf_raw!r})"
                )
        if "mac_max_mid_pass_growth" in sobj or "max_mid_pass_growth" in mh:
            live_gr_raw = sobj["mac_max_mid_pass_growth"] if "mac_max_mid_pass_growth" in sobj else mh.get("max_mid_pass_growth")
            live_gr = _f(live_gr_raw)
            if live_gr is None or live_gr != 0.0:
                hard_fails.append(
                    f"embedded_afd_stats: {spath}.mac_max_mid_pass_growth must be finite 0 (got {live_gr_raw!r})"
                )
        if declared_local_layers_set and "local_layers" in sobj:
            live_k = _f(sobj.get("local_layers"))
            if live_k is None or int(live_k) not in declared_local_layers_set:
                hard_fails.append(
                    f"embedded_afd_stats: {spath}.local_layers={sobj.get('local_layers')!r} not in declared local_layers={sorted(declared_local_layers_set)}"
                )
        if declared_remote_layers is not None and "remote_layers" in sobj:
            live_r = _f(sobj.get("remote_layers"))
            if live_r is None or int(live_r) != declared_remote_layers:
                hard_fails.append(
                    f"embedded_afd_stats: {spath}.remote_layers={sobj.get('remote_layers')!r} != declared remote_layers={declared_remote_layers}"
                )
        if "gpu_vram_peak_bytes" in sobj:
            raw_vb = sobj.get("gpu_vram_peak_bytes")
            if raw_vb is None or isinstance(raw_vb, (bool, str)):
                hard_fails.append(
                    f"embedded_afd_stats: {spath}.gpu_vram_peak_bytes must be numeric/list (got {raw_vb!r})"
                )
            else:
                vb_list = raw_vb if isinstance(raw_vb, list) else [raw_vb]
                peak_gibs = []
                for vb in vb_list:
                    if isinstance(vb, (bool, str)) or _f(vb) is None or float(_f(vb)) < 0.0:
                        hard_fails.append(
                            f"embedded_afd_stats: {spath}.gpu_vram_peak_bytes contains invalid entry {vb!r}"
                        )
                    elif float(_f(vb)) > 0.0:
                        peak_gibs.append(float(_f(vb)) / float(1024 ** 3))
                if cuda_sim_per_rank_caps and peak_gibs:
                    max_live_gib = max(peak_gibs)
                    for cap_lbl, per_cap in cuda_sim_per_rank_caps:
                        if max_live_gib > per_cap + 1e-3:
                            hard_fails.append(
                                f"embedded_afd_stats: {spath}.gpu_vram_peak_bytes={max_live_gib:.2f} GiB > {cap_lbl} cap={per_cap:.2f} GiB"
                            )

    # 5. Exact parity integrity (non-waivable; deny-by-default recursive scan across c1/parity/context/long_context/opt_in_drafter)
    par = mt.get("parity") if isinstance(mt.get("parity"), dict) else {}
    pstatus = str(par.get("status") or "").strip().lower()
    if pstatus != "exact":
        hard_fails.append(f"parity_integrity: metrics.parity.status must be 'exact' (got {pstatus!r})")

    for section in ("c1", "parity", "context", "long_context", "opt_in_drafter"):
        if section in mt and mt[section] is not None:
            _scan_parity(mt[section], f"metrics.{section}", hard_fails)

    if data.get("fingerprint_schema") == 2:
        from bench.regression_budget import parity_proof

        hard_fails.extend(f"parity_integrity: {msg}" for msg in parity_proof(mt))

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

    # 5b2. Optional metrics.fidelity schema validation (sibling to metrics.parity; never touches _scan_parity)
    if "fidelity" in mt and mt.get("fidelity") is not None:
        _validate_fidelity(mt.get("fidelity"), hard_fails)

    # 5c. Unified Context Accessor & Non-waivable Fast Context Policy
    ctx_entries, ctx_errs = extract_context_rows(mt)
    hard_fails.extend(ctx_errs)

    def _is_measured_ctx_row(cv: dict[str, Any], min_tokens: int) -> bool:
        pt = _f(cv.get("prompt_tokens"))
        ct = _f(cv.get("cold_ttft_s"))
        wt = _f(cv.get("warm_ttft_s"))
        return (
            pt is not None and pt >= min_tokens
            and ct is not None and ct > 0.0
            and wt is not None and wt >= 0.0
        )

    for entry in ctx_entries:
        lbl = entry["label"]
        cv = entry["row"]
        path_prefix = entry["path"]
        pt_v = _f(cv.get("prompt_tokens"))
        ct_v = _f(cv.get("cold_ttft_s"))
        wt_v = _f(cv.get("warm_ttft_s"))
        if pt_v is None or pt_v <= 0.0:
            hard_fails.append(f"context_policy: {path_prefix}.prompt_tokens must be a finite number > 0 (got {cv.get('prompt_tokens')!r})")
        is_512k_plus = (pt_v is not None and pt_v >= 500000.0) or bool(
            re.match(r"^(512k|1m)\b", lbl.strip(), re.IGNORECASE)
        )
        if is_512k_plus:
            if ct_v is not None and ct_v > 0.0:
                hard_fails.append(
                    f"context_policy: {path_prefix} ({lbl}) violates 512K/1M cold prefill ban (prompt_tokens={pt_v}, cold_ttft_s={ct_v})"
                )
        else:
            # Validate EVERY context row (not only 8K/32K!) carries valid positive latency/throughput fields
            if ct_v is None or ct_v <= 0.0:
                hard_fails.append(
                    f"context_policy: {path_prefix} ({lbl}).cold_ttft_s must be finite > 0 (got {cv.get('cold_ttft_s')!r})"
                )
            if wt_v is None or wt_v < 0.0:
                hard_fails.append(
                    f"context_policy: {path_prefix} ({lbl}).warm_ttft_s must be finite >= 0 (got {cv.get('warm_ttft_s')!r})"
                )
            for pf_key in ("cold_prefill_tok_s", "prefill_tok_s"):
                if pf_key in cv and cv.get(pf_key) is not None:
                    pf_v = _f(cv.get(pf_key))
                    if pf_v is None or pf_v <= 0.0:
                        hard_fails.append(
                            f"context_policy: {path_prefix} ({lbl}).{pf_key} must be finite > 0 (got {cv.get(pf_key)!r})"
                        )

    if len(ctx_entries) < 2:
        if not ctx_errs:
            hard_fails.append(
                f"context_policy: at least 2 measured context rows required across metrics.context/long_context (got {len(ctx_entries)})"
            )
    else:
        has_8k = any(
            re.match(r"^8k\b", e["label"].strip(), re.IGNORECASE) and _is_measured_ctx_row(e["row"], 7500)
            for e in ctx_entries
        )
        has_32k = any(
            re.match(r"^32k\b", e["label"].strip(), re.IGNORECASE) and _is_measured_ctx_row(e["row"], 30000)
            for e in ctx_entries
        )
        if not has_8k or not has_32k:
            norm_labels = [e["label"].strip() for e in ctx_entries]
            hard_fails.append(
                f"context_policy: measured context rows must include real ^8k\\b (>=7500 tok) and ^32k\\b (>=30000 tok) cold+warm measurements (got {norm_labels})"
            )

    raw_max_ctx = cfg.get("max_context") if resolved_mode == "hybrid" else eng.get("max_context_verified", eng.get("context_len"))
    max_ctx_val: float | None = None
    if raw_max_ctx is not None:
        max_ctx_val = _f(raw_max_ctx)
        if max_ctx_val is None or max_ctx_val <= 0.0:
            hard_fails.append(
                f"context_policy: max_context must be a finite positive number when present (got {raw_max_ctx!r})"
            )
    claims_lc = bool(data.get("claims_long_context") is True or cfg.get("claims_long_context") is True)
    if (max_ctx_val is not None and max_ctx_val >= 262144) or claims_lc:
        required_cp_tok = max(262144, int(max_ctx_val)) if (max_ctx_val is not None and max_ctx_val >= 262144) else 262144
        cp = mt.get("capacity_proof")
        if not isinstance(cp, dict):
            hard_fails.append(
                "context_policy: metrics.capacity_proof is required when max_context >= 262144 or claims_long_context is true"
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

    # 6. Waivers & Gate 5 empirical roofline / breakdown / step_anatomy / drafter_net / concurrency
    rf = mt.get("roofline") if isinstance(mt.get("roofline"), dict) else {}
    if not rf:
        hard_fails.append("roofline: metrics.roofline object is required")

    combined_raw_waivers: list[Any] = []
    if isinstance(rf.get("waivers"), list):
        combined_raw_waivers.extend(rf["waivers"])
    elif rf.get("waivers") is not None:
        hard_fails.append("waiver_policy: metrics.roofline.waivers must be a list")
    if isinstance(data.get("waivers"), list):
        combined_raw_waivers.extend(data["waivers"])
    elif data.get("waivers") is not None:
        hard_fails.append("waiver_policy: top-level waivers must be a list")

    waived, w_errs = _validate_waivers(
        combined_raw_waivers,
        is_anchor=anchor_flag,
        receipt_ts=receipt_ts,
        now_utc=now,
    )
    hard_fails.extend(w_errs)

    if rf:
        rf_status = str(rf.get("status") or "").strip().lower()
        if rf_status not in ("pass", "warn", "waived"):
            hard_fails.append(f"gate5_roofline: metrics.roofline.status must be pass/warn/waived (got {rf.get('status')!r})")
        elif rf_status == "waived":
            if anchor_flag:
                hard_fails.append("waiver_policy: metrics.roofline.status='waived' is disallowed on anchor receipts")
            elif not waived:
                hard_fails.append(
                    "waiver_policy: metrics.roofline.status='waived' requires at least one valid, unexpired, policy-compliant waiver"
                )
        if resolved_mode == "standalone":
            # Cross-check standalone roofline summary fields against live metrics so stale blocks fail closed.
            rf_pf32 = _f(rf.get("prefill_32k_cold_tok_s"))
            ctx_m = mt.get("context") if isinstance(mt.get("context"), dict) else {}
            live_32k = ctx_m.get("32k") or ctx_m.get("32K") or {}
            live_pf32 = _f(live_32k.get("cold_prefill_tok_s")) if isinstance(live_32k, dict) else None
            if rf_pf32 is not None and live_pf32 is not None and live_pf32 > 0.0:
                if abs(rf_pf32 - live_pf32) > max(1.0, 0.01 * live_pf32):
                    hard_fails.append(
                        f"gate5_roofline: standalone roofline.prefill_32k_cold_tok_s ({rf_pf32:.2f}) diverges from live context.32k.cold_prefill_tok_s ({live_pf32:.2f})"
                    )
            rf_dram_eff = _f(rf.get("dram_efficiency_pct"))
            rf_bound = _f(rf.get("dram_bound_decode_tok_s"))
            c1_m = mt.get("c1") if isinstance(mt.get("c1"), dict) else {}
            live_off = _f(c1_m.get("undrafted_pooled_tok_s"))
            if live_off is None:
                live_off = _f(c1_m.get("pooled_tok_s"))
            if rf_dram_eff is not None and rf_bound is not None and rf_bound > 0.0 and live_off is not None and live_off > 0.0:
                exp_eff = (100.0 * live_off) / rf_bound
                if abs(rf_dram_eff - exp_eff) > 1.0:
                    hard_fails.append(
                        f"gate5_roofline: standalone roofline.dram_efficiency_pct ({rf_dram_eff:.2f}%) diverges from live undrafted/dram_bound ({exp_eff:.2f}%)"
                    )

    # Fail-closed breakdown & step_anatomy
    _check_breakdown_and_step_anatomy(data, mode=resolved_mode, waived=waived, hard_fails=hard_fails, soft_warns=soft_warns)

    # Optional v2 telemetry & per-C concurrency_stats schema checks (fail-closed when present)
    _check_telemetry_v2_and_concurrency_stats(mt, mode=resolved_mode, hard_fails=hard_fails, root_data=data)

    # Fail-closed drafter_net (legacy + Qwen4 + standalone + opt_in_drafter)
    _check_drafter_net(data, waived=waived, hard_fails=hard_fails, soft_warns=soft_warns)

    floors = rf.get("empirical_floors") if isinstance(rf.get("empirical_floors"), dict) else {}
    pathologies = rf.get("pathologies") if isinstance(rf.get("pathologies"), dict) else {}

    def _first_numeric(candidates: list[tuple[dict[str, Any], str, str]]) -> tuple[float | None, bool]:
        """Return `(value, present_flag)` — detects both missing and malformed numeric fields."""
        for container, key, path in candidates:
            if key in container and container[key] is not None:
                val = _f(container[key])
                if val is None:
                    hard_fails.append(f"gate5_roofline: {path} must be a finite number (got {container[key]!r})")
                    return None, True
                return val, True
        return None, False

    dvfs, dvfs_present = _first_numeric([
        (floors, "dvfs_droop_ratio", "metrics.roofline.empirical_floors.dvfs_droop_ratio"),
        (pathologies, "dvfs_droop_ratio", "metrics.roofline.pathologies.dvfs_droop_ratio"),
    ])
    if rf and resolved_mode == "hybrid" and not dvfs_present:
        hard_fails.append(
            "dvfs_droop_ratio: hybrid receipt missing required dvfs_droop_ratio in metrics.roofline.empirical_floors / pathologies"
        )
    elif dvfs is not None:
        if dvfs <= 0.0:
            hard_fails.append(f"dvfs_droop_ratio: must be finite > 0 (got {dvfs!r})")
        else:
            dvfs_block_ratios = (
                (floors.get("dvfs") or {}).get("guarded_block_ratios")
                if isinstance(floors, dict) and isinstance(floors.get("dvfs"), dict)
                else None
            )
            worst_block = (
                max(float(x) for x in dvfs_block_ratios)
                if isinstance(dvfs_block_ratios, list)
                and len(dvfs_block_ratios) == 2
                and all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
                    for x in dvfs_block_ratios
                )
                else None
            )
            if dvfs > HARD_DVFS_DROOP_MAX:
                gap = dvfs / HARD_DVFS_DROOP_MAX
                if data.get("fingerprint_schema") == 2:
                    # The lab release check binds the warning to the raw attempts,
                    # the receipt hash, and the published explanation.
                    soft_warns.append(f"dvfs_droop_ratio: investigate {dvfs:.4f}x after a 20 ms gap (limit {HARD_DVFS_DROOP_MAX}x)")
                    if rf.get("status") not in ("warn", "fail"):
                        hard_fails.append("dvfs_droop_ratio: the investigation must be visible in the roofline status")
                elif not _waiver_covers(waived, ("dvfs_droop_ratio",), gap_ratio=gap):
                    hard_fails.append(f"dvfs_droop_ratio: {dvfs:.2f}x > {HARD_DVFS_DROOP_MAX}x (gap={gap:.2f}x)")
            elif data.get("fingerprint_schema") == 2 and worst_block is not None and worst_block > HARD_DVFS_DROOP_MAX:
                soft_warns.append(
                    f"dvfs_droop_ratio: investigate block droop {worst_block:.4f}x after a 20 ms gap "
                    f"(pooled {dvfs:.4f}x, limit {HARD_DVFS_DROOP_MAX}x)"
                )
                if rf.get("status") not in ("warn", "fail"):
                    hard_fails.append("dvfs_droop_ratio: the investigation must be visible in the roofline status")

    wcr, wcr_present = _first_numeric([
        (floors, "wire_coalescing_ratio", "metrics.roofline.empirical_floors.wire_coalescing_ratio"),
        (pathologies, "wire_coalescing_ratio", "metrics.roofline.pathologies.wire_coalescing_ratio"),
    ])
    if rf and resolved_mode == "hybrid" and not wcr_present:
        hard_fails.append(
            "wire_coalescing_ratio: hybrid receipt missing required wire_coalescing_ratio in metrics.roofline.empirical_floors / pathologies"
        )
    elif wcr is not None:
        if wcr <= 0.0:
            hard_fails.append(f"wire_coalescing_ratio: must be finite > 0 (got {wcr!r})")
        elif wcr > HARD_WIRE_COALESCE_MAX:
            gap = wcr / HARD_WIRE_COALESCE_MAX
            if not _waiver_covers(waived, ("wire_coalescing_ratio", "rpc_wire_ratio"), gap_ratio=gap):
                hard_fails.append(f"wire_coalescing_ratio: {wcr:.2f}x > {HARD_WIRE_COALESCE_MAX}x (gap={gap:.2f}x)")

    live_dram, live_dram_present = _first_numeric([
        (rf, "live_dram_efficiency_pct", "metrics.roofline.live_dram_efficiency_pct"),
        (pathologies, "live_dram_eff_pct", "metrics.roofline.pathologies.live_dram_eff_pct"),
        (pathologies, "live_dram_efficiency_pct", "metrics.roofline.pathologies.live_dram_efficiency_pct"),
    ])
    if rf and resolved_mode == "hybrid" and not live_dram_present:
        hard_fails.append(
            "live_dram_eff: hybrid receipt missing required live_dram_efficiency_pct in metrics.roofline / pathologies"
        )
    elif live_dram is not None:
        if live_dram <= 0.0:
            hard_fails.append(f"live_dram_eff: must be finite > 0 (got {live_dram!r})")
        elif live_dram < HARD_LIVE_DRAM_EFF_MIN_PCT:
            gap = (HARD_LIVE_DRAM_EFF_MIN_PCT / live_dram) if live_dram > 0.0 else float("inf")
            if not _waiver_covers(waived, ("live_dram_eff",), gap_ratio=gap):
                hard_fails.append(f"live_dram_eff: {live_dram:.1f}% < {HARD_LIVE_DRAM_EFF_MIN_PCT:.0f}%")

    dram_eff, dram_eff_present = _first_numeric([(rf, "dram_efficiency_pct", "metrics.roofline.dram_efficiency_pct")])
    if rf and not dram_eff_present:
        hard_fails.append("gate5_roofline: missing required metrics.roofline.dram_efficiency_pct")
    elif dram_eff is not None:
        if dram_eff <= 0.0:
            hard_fails.append(f"gate5_roofline: metrics.roofline.dram_efficiency_pct must be finite > 0 (got {dram_eff!r})")
        elif dram_eff < SOFT_DRAM_EFF_MIN_PCT:
            gap = (SOFT_DRAM_EFF_MIN_PCT / dram_eff) if dram_eff > 0.0 else float("inf")
            if not _waiver_covers(waived, ("dram_efficiency_pct",), gap_ratio=gap):
                soft_warns.append(
                    f"dram_efficiency_pct: {dram_eff:.1f}% (< {SOFT_DRAM_EFF_MIN_PCT:.0f}% advisory target)"
                )

    # Roofline fail-closed utilization floors (when reported on metrics.roofline)
    dec_util, _ = _first_numeric([
        (rf, "decode_utilization_pct", "metrics.roofline.decode_utilization_pct"),
        (rf, "decode_dram_util_pct", "metrics.roofline.decode_dram_util_pct"),
    ])
    if dec_util is not None:
        if dec_util <= 0.0:
            hard_fails.append(f"decode_utilization: must be finite > 0 (got {dec_util!r})")
        elif dec_util < HARD_TIER1_DECODE_UTIL_MIN_PCT:
            gap = HARD_TIER1_DECODE_UTIL_MIN_PCT / dec_util
            if not _waiver_covers(waived, ("decode_utilization",), gap_ratio=gap):
                hard_fails.append(
                    f"decode_utilization: {dec_util:.1f}% < {HARD_TIER1_DECODE_UTIL_MIN_PCT:.0f}% roofline floor"
                )

    pf_util, _ = _first_numeric([
        (rf, "prefill_utilization_pct", "metrics.roofline.prefill_utilization_pct"),
        (rf, "prefill_32k_cublaslt_bf16_util_pct", "metrics.roofline.prefill_32k_cublaslt_bf16_util_pct"),
        (rf, "prefill_32k_nax_util_pct", "metrics.roofline.prefill_32k_nax_util_pct"),
        (rf, "prefill_32k_ptx_bf16_util_pct", "metrics.roofline.prefill_32k_ptx_bf16_util_pct"),
    ])
    if pf_util is not None:
        if pf_util <= 0.0:
            hard_fails.append(f"prefill_utilization: must be finite > 0 (got {pf_util!r})")
        elif pf_util < HARD_TIER1_PREFILL_UTIL_MIN_PCT:
            gap = HARD_TIER1_PREFILL_UTIL_MIN_PCT / pf_util
            if not _waiver_covers(waived, ("prefill_utilization",), gap_ratio=gap):
                hard_fails.append(
                    f"prefill_utilization: {pf_util:.1f}% < {HARD_TIER1_PREFILL_UTIL_MIN_PCT:.0f}% roofline floor"
                )

    # Tier 4 fail-closed external reference ratio floor (`ours / external >= 0.50`, §5.4)
    ext_groups: list[tuple[str, dict[str, Any]]] = []
    for rfk, rfv in rf.items():
        if isinstance(rfv, dict) and str(rfk).startswith("ours_over_"):
            ext_groups.append((str(rfk), rfv))
    if isinstance(rf.get("external_ratios"), dict):
        for ek, ev in rf["external_ratios"].items():
            if isinstance(ev, dict):
                ext_groups.append((f"external_ratios.{ek}", ev))
    for grp_name, grp_map in ext_groups:
        for mk, mv in grp_map.items():
            if mv is None:
                continue
            rv = _f(mv)
            if rv is None or rv <= 0.0:
                hard_fails.append(f"external_ratio: {grp_name}.{mk} must be finite > 0 (got {mv!r})")
            elif rv < HARD_TIER4_EXTERNAL_RATIO_MIN:
                gap = HARD_TIER4_EXTERNAL_RATIO_MIN / rv
                if not _waiver_covers(waived, ("external_ratio",), gap_ratio=gap):
                    hard_fails.append(
                        f"external_ratio: {grp_name}.{mk}={rv:.4f} < {HARD_TIER4_EXTERNAL_RATIO_MIN:.2f} Tier 4 blocking floor"
                    )

    # Concurrency scaling sanity (fail closed on malformed rows or missing scaling pairs!)
    conc_rows = mt.get("concurrency")
    if data.get("fingerprint_schema") == 2:
        _, scaling_failures = check_concurrency_windows(data)
        hard_fails.extend(scaling_failures)
    elif not isinstance(conc_rows, list) or not conc_rows:
        hard_fails.append("concurrency_scaling: missing required non-empty metrics.concurrency list")
    else:
        by_c: dict[int, float] = {}
        for ridx, row in enumerate(conc_rows):
            if not isinstance(row, dict) or not row:
                hard_fails.append(f"concurrency_scaling: metrics.concurrency[{ridx}] must be a non-empty object")
                continue
            raw_c = row.get("concurrency") if "concurrency" in row else row.get("c")
            cf = _f(raw_c)
            if cf is None or cf < 1.0 or float(int(cf)) != cf:
                hard_fails.append(
                    f"concurrency_scaling: metrics.concurrency[{ridx}].concurrency must be an integer >= 1 (got {raw_c!r})"
                )
                continue
            raw_agg = row.get("agg_tok_s") if "agg_tok_s" in row else row.get("tok_s")
            agg = _f(raw_agg)
            if agg is None or agg <= 0.0:
                hard_fails.append(
                    f"concurrency_scaling: metrics.concurrency[{ridx}].agg_tok_s must be finite > 0 (got {raw_agg!r})"
                )
                continue
            ci = int(cf)
            if ci in by_c:
                hard_fails.append(f"concurrency_scaling: duplicate concurrency={ci} row in metrics.concurrency")
                continue
            by_c[ci] = agg

        base_c1 = c1_tps if (c1_tps is not None and c1_tps > 0.0) else by_c.get(1)
        if base_c1 is None or base_c1 <= 0.0:
            hard_fails.append("concurrency_scaling: missing valid positive C=1 throughput baseline")
        else:
            bd_dict = mt.get("breakdown") if isinstance(mt.get("breakdown"), dict) else {}
            sa_dict = bd_dict.get("step_anatomy") if isinstance(bd_dict.get("step_anatomy"), dict) else {}
            pingpong_active = bool(cfg.get("pingpong") or sa_dict.get("pingpong_min_rows") or sa_dict.get("c8_pingpong_calls"))
            if pingpong_active and 2 not in by_c:
                hard_fails.append("concurrency_scaling: ping-pong enabled but required C=2 row is missing from metrics.concurrency")
            if 8 not in by_c:
                hard_fails.append("concurrency_scaling: required C=8 row is missing from metrics.concurrency")
            if pingpong_active and 2 in by_c and by_c[2] < base_c1 * 0.99:
                gap = (base_c1 / by_c[2]) if by_c[2] > 0.0 else float("inf")
                if not _waiver_covers(waived, ("concurrency_scaling",), gap_ratio=gap):
                    hard_fails.append(f"concurrency_scaling: C=2 ({by_c[2]:.2f}) < C=1 ({base_c1:.2f}) with ping-pong enabled")
            if 4 in by_c and by_c[4] < base_c1 * 0.99:
                gap = (base_c1 / by_c[4]) if by_c[4] > 0.0 else float("inf")
                if not _waiver_covers(waived, ("concurrency_scaling",), gap_ratio=gap):
                    hard_fails.append(f"concurrency_scaling: C=4 ({by_c[4]:.2f}) < C=1 ({base_c1:.2f})")
            if 8 in by_c and by_c[8] < base_c1 * 0.99:
                gap = (base_c1 / by_c[8]) if by_c[8] > 0.0 else float("inf")
                if not _waiver_covers(waived, ("concurrency_scaling",), gap_ratio=gap):
                    hard_fails.append(f"concurrency_scaling: C=8 ({by_c[8]:.2f}) < C=1 ({base_c1:.2f})")

    # Long-context warm prefix cache check (applied identically to every row from extract_context_rows; fail closed!)
    for entry in ctx_entries:
        lbl = entry["label"]
        cv = entry["row"]
        path_prefix = entry["path"]
        cold_t, _ = _first_numeric([(cv, "cold_ttft_s", f"{path_prefix}.cold_ttft_s")])
        warm_t, _ = _first_numeric([(cv, "warm_ttft_s", f"{path_prefix}.warm_ttft_s")])
        ptok, _ = _first_numeric([(cv, "prompt_tokens", f"{path_prefix}.prompt_tokens")])
        wcached, wcached_present = _first_numeric([(cv, "warm_cached_tokens", f"{path_prefix}.warm_cached_tokens")])
        is_512k_plus = (ptok is not None and ptok >= 500000.0) or bool(
            re.match(r"^(512k|1m)\b", lbl.strip(), re.IGNORECASE)
        )
        is_long_row = (not is_512k_plus) and (
            (ptok is not None and ptok >= 7500)
            or bool(re.match(r"^(8|16|32|64|80|128|131|256|262)k\b", lbl.strip(), re.IGNORECASE))
        )
        if is_long_row and cold_t is not None and warm_t is not None and cold_t > 0:
            frac = warm_t / cold_t
            if frac > HARD_WARM_TTFT_MAX_FRAC:
                gap = frac / HARD_WARM_TTFT_MAX_FRAC
                if not _waiver_covers(waived, ("prefill_roofline",), gap_ratio=gap):
                    hard_fails.append(
                        f"prefill_roofline: {lbl} warm_ttft={warm_t:.3f}s > 50% of cold_ttft={cold_t:.3f}s"
                    )
        if is_long_row and ptok is not None and ptok > 0:
            if not wcached_present:
                hard_fails.append(
                    f"prefill_roofline: {path_prefix} ({lbl}) missing required warm_cached_tokens for warm prefix cache verification"
                )
            elif wcached is not None:
                if wcached < 0.0:
                    hard_fails.append(
                        f"prefill_roofline: {path_prefix} ({lbl}).warm_cached_tokens must be finite >= 0 (got {wcached!r})"
                    )
                else:
                    hit_frac = wcached / ptok
                    if hit_frac < HARD_WARM_CACHE_MIN_FRAC:
                        gap = (HARD_WARM_CACHE_MIN_FRAC / hit_frac) if hit_frac > 0.0 else float("inf")
                        if not _waiver_covers(waived, ("prefill_roofline",), gap_ratio=gap):
                            hard_fails.append(
                                f"prefill_roofline: {lbl} warm_cached_tokens={int(wcached)}/{int(ptok)} ({hit_frac * 100.0:.1f}% < 50%)"
                            )

    exit_code = 1 if hard_fails else (2 if soft_warns else 0)
    failing_gates = sorted({extract_gate_name(hf) for hf in hard_fails})
    warning_gates = sorted({extract_gate_name(sw) for sw in soft_warns})

    return {
        "name": name,
        "id": data.get("id"),
        "mode": resolved_mode,
        "anchor": anchor_flag,
        "ok": len(hard_fails) == 0,
        "exit_code": exit_code,
        "hard_fails": hard_fails,
        "soft_warns": soft_warns,
        "waivers": sorted(waived.keys()),
        "failing_gates": failing_gates,
        "warning_gates": warning_gates,
    }


def summarize_failures_by_gate(results: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return deterministic mapping `gate_name -> sorted unique failing receipt names`."""
    by_gate: dict[str, set[str]] = {}
    for r in results:
        rname = str(r.get("name") or r.get("id") or "<unknown>")
        for hf in r.get("hard_fails") or []:
            gate = extract_gate_name(hf)
            by_gate.setdefault(gate, set()).add(rname)
    return {g: sorted(names) for g, names in sorted(by_gate.items())}


def summarize_warnings_by_gate(results: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return deterministic mapping `gate_name -> sorted unique soft-warning receipt names`."""
    by_gate: dict[str, set[str]] = {}
    for r in results:
        rname = str(r.get("name") or r.get("id") or "<unknown>")
        for sw in r.get("soft_warns") or []:
            gate = extract_gate_name(sw)
            by_gate.setdefault(gate, set()).add(rname)
    return {g: sorted(names) for g, names in sorted(by_gate.items())}


def _collect_paths(targets: list[str], *, include_baselines: bool = False) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()

    def _add(fp: Path) -> None:
        rp = fp.resolve()
        if rp not in seen:
            seen.add(rp)
            paths.append(fp)

    for raw in targets:
        p = Path(raw)
        if p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix.lower() == ".json":
                    _add(fp)
        elif p.is_file():
            _add(p)
        else:
            raise FileNotFoundError(f"Receipt path not found: {raw}")

    if include_baselines:
        bdir = _REPO_ROOT / "benchmarks" / "baselines"
        if bdir.is_dir():
            for fp in sorted(bdir.rglob("*.json")):
                if fp.is_file():
                    _add(fp)
    return paths


def _rel_or_name(fp: Path) -> str:
    rel = _relative_to_repo(fp.resolve(), _REPO_ROOT.resolve())
    return rel if rel is not None else fp.name


def _resolve_file_repo_context(fp: Path) -> tuple[str, str | None, Path | None]:
    """Return `(display_name, rel_path_in_root, repo_root)` for a validated file path.

    - Files inside `_REPO_ROOT` bind to `_REPO_ROOT`'s authoritative `models/catalog.json`.
    - Files inside an external repo containing `models/catalog.json` or a
      `benchmarks/receipts/` / `benchmarks/baselines/` subtree bind to that root so a missing
      or null `anchor_receipts` registry fails closed (`anchor_registry_missing`).
    - Genuinely standalone external files (e.g. `/tmp/foo.json`) return `(str(rp), None, None)`
      so they do not collide with `_REPO_ROOT`'s catalog.
    """
    rp = fp.resolve()
    repo_res = _REPO_ROOT.resolve()
    rel = _relative_to_repo(rp, repo_res)
    if rel is not None:
        return rel, rel, _REPO_ROOT
    for parent in rp.parents:
        if (parent / "models" / "catalog.json").is_file():
            rel_p = _relative_to_repo(rp, parent)
            if rel_p is not None:
                return rel_p, rel_p, parent
    parts = rp.parts
    ci = sys.platform in ("darwin", "win32")
    for idx in range(len(parts) - 2):
        p0 = parts[idx].lower() if ci else parts[idx]
        p1 = parts[idx + 1].lower() if ci else parts[idx + 1]
        if p0 == "benchmarks" and p1 in ("receipts", "baselines"):
            candidate_root = Path(*parts[:idx])
            rel_c = _relative_to_repo(rp, candidate_root)
            if rel_c is not None:
                return rel_c, rel_c, candidate_root
    return str(rp), None, None


def _matches_exact_disk_case(root: Path, rel_path: str) -> bool:
    """Return True iff every component of rel_path matches the exact on-disk directory entry spelling."""
    cur = root
    for part in Path(rel_path).parts:
        try:
            entries = os.listdir(cur)
        except OSError:
            return False
        if part not in entries:
            return False
        cur = cur / part
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Tier 0 fail-closed validator for HybridAFD benchmark receipts & standalone baselines"
    )
    ap.add_argument("paths", nargs="*", help="Receipt/baseline JSON file(s) or directory(ies)")
    ap.add_argument(
        "--include-baselines",
        action="store_true",
        help="Also validate benchmarks/baselines/*.json through the same fail-closed validator (mode=standalone)",
    )
    ap.add_argument(
        "--mode",
        choices=("auto", "hybrid", "standalone"),
        default="auto",
        help="Force validation mode (default: auto-detect from schema/rig.mode)",
    )
    ap.add_argument(
        "--check-fingerprints",
        action="store_true",
        help="Also verify each receipt's chip-scoped kernel_fingerprint against the local tree",
    )
    ap.add_argument(
        "--summary-by-gate",
        action="store_true",
        help="Emit deterministic summary of failing receipts grouped by gate",
    )
    ap.add_argument("--certified-engine", metavar="SHA",
                    help="Require schema 2, full parity evidence, and this exact 40-hex engine commit")
    ap.add_argument("--allow-equivalent-engine", action="append", default=[], metavar="SHA",
                    help="Additional 40-hex ancestor engine commit proven fingerprint-equivalent to --certified-engine (repeatable)")
    ap.add_argument("--regression-exempt-new", action="append", default=[], metavar="REL_PATH",
                    help="Skip comparison only for this new, explicitly non-anchor receipt (repeatable)")
    ap.add_argument("--regression-base", metavar="REF",
                    help="Compare measured C=1, C=8, TTFT and memory to matching receipts at a Git revision")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON summary")
    args = ap.parse_args(argv)

    if args.certified_engine is not None and not re.fullmatch(r"[0-9a-f]{40}", args.certified_engine):
        ap.error("--certified-engine requires a full 40-hex Git commit")
    equiv_engines = set(args.allow_equivalent_engine)
    if equiv_engines and not args.certified_engine:
        ap.error("--allow-equivalent-engine requires --certified-engine")
    if any(not re.fullmatch(r"[0-9a-f]{40}", s) for s in equiv_engines):
        ap.error("--allow-equivalent-engine requires a full 40-hex Git commit")
    exemptions = set(args.regression_exempt_new)
    if exemptions and not args.regression_base:
        ap.error("--regression-exempt-new requires --regression-base")
    if any(not re.fullmatch(r"benchmarks/(receipts|baselines)/[A-Za-z0-9_.-]+\.json", path)
           for path in exemptions):
        ap.error("--regression-exempt-new requires a canonical repository-relative receipt path")
    targets = list(args.paths)
    if not targets:
        if args.include_baselines:
            targets = [str(_REPO_ROOT / "benchmarks" / "receipts")]
        else:
            print("[FAIL] Provide one or more receipt/baseline paths (or --include-baselines)", file=sys.stderr)
            return 1

    try:
        files = _collect_paths(targets, include_baselines=args.include_baselines)
    except FileNotFoundError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    if not files:
        print("[FAIL] No receipt JSON files found", file=sys.stderr)
        return 1

    regression_sha = None
    if args.regression_base is not None:
        from bench import regression_budget

        try:
            regression_sha = regression_budget.resolve_base(_REPO_ROOT, args.regression_base)
        except (OSError, ValueError, subprocess.SubprocessError):
            error = {"ok": False, "exit_code": 1, "error": "Cannot resolve --regression-base to a Git commit"}
            print(json.dumps(error) if args.as_json else error["error"])
            return 1

    historical_folded: set[str] = set()
    if exemptions:
        # A missing blob or failed Git command is never evidence that a path is new.
        # Compare casefolded paths across the full tree so case-variant paths on
        # case-insensitive filesystems (e.g. macOS APFS) cannot spoof a historical file.
        try:
            raw_tree = subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", "-z", regression_sha],
                cwd=_REPO_ROOT, text=True, stderr=subprocess.PIPE,
            ).split("\0")
            historical_folded = {p.casefold() for p in raw_tree if p}
        except (OSError, subprocess.SubprocessError, UnicodeError):
            message = "regression_budget: cannot verify new paths against regression base"
            print(json.dumps({"ok": False, "exit_code": 1, "error": message}) if args.as_json else message)
            return 1

    results: list[dict[str, Any]] = []
    fp_collection_records: list[tuple[str, dict[str, Any], int, Path]] = []
    for fp in files:
        rel_disp, rel_in_root, effective_root = _resolve_file_repo_context(fp)
        try:
            raw_text = fp.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            results.append({
                "name": rel_disp,
                "id": None,
                "mode": args.mode,
                "anchor": True,
                "ok": False,
                "exit_code": 1,
                "hard_fails": [f"unreadable: {exc}"],
                "soft_warns": [],
                "waivers": [],
                "failing_gates": ["unreadable"],
                "warning_gates": [],
            })
            continue
        try:
            data = json.loads(
                raw_text,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
            data = unpack(data)
        except (json.JSONDecodeError, ValueError) as exc:
            results.append({
                "name": rel_disp,
                "id": None,
                "mode": args.mode,
                "anchor": True,
                "ok": False,
                "exit_code": 1,
                "hard_fails": [f"invalid_json: {exc}"],
                "soft_warns": [],
                "waivers": [],
                "failing_gates": ["invalid_json"],
                "warning_gates": [],
            })
            continue
        res = validate_receipt_data(
            data,
            raw_text=raw_text,
            name=rel_disp,
            mode=args.mode,
            rel_path=rel_in_root,
            repo_root=effective_root,
        )
        if args.certified_engine:
            allowed_commits = {args.certified_engine} | equiv_engines
            engine = data.get("engine") if isinstance(data, dict) else None
            rec_commit = engine.get("commit") if isinstance(engine, dict) else None
            if (not isinstance(engine, dict) or rec_commit not in allowed_commits
                    or data.get("fingerprint_schema") != 2 or type(data.get("fingerprint_schema")) is not int):
                res["hard_fails"].append("engine_identity: expected fingerprint_schema 2 and exact certified engine commit")
            else:
                res["hard_fails"].extend(certified_windows(data, res["mode"], rec_commit))
            if res.get("waivers"):
                res["hard_fails"].append("engine_identity: certification requires zero waivers")
            if res["hard_fails"]:
                res["ok"] = False
                res["exit_code"] = 1
                res["failing_gates"] = sorted({extract_gate_name(hf) for hf in res["hard_fails"]})
        if regression_sha and rel_in_root in exemptions:
            if (rel_in_root.casefold() in historical_folded
                    or effective_root != _REPO_ROOT
                    or not _matches_exact_disk_case(_REPO_ROOT, rel_in_root)
                    or res["anchor"]
                    or not isinstance(data, dict) or data.get("anchor") is not False):
                res["hard_fails"].append(
                    f"regression_budget: {rel_disp} must be a new, explicitly non-anchor receipt")
                res["ok"] = False
                res["exit_code"] = 1
                res["failing_gates"] = sorted({extract_gate_name(hf) for hf in res["hard_fails"]})
            else:
                res["regression_exempt_new"] = True
        elif regression_sha:
            try:
                text = regression_budget.reference_text(_REPO_ROOT, regression_sha, rel_in_root or "")
                baseline = unpack(json.loads(text, parse_constant=_reject_json_constant, object_pairs_hook=_reject_duplicate_keys))
                evidence = {}
                if data.get("fingerprint_schema") == 2 and baseline.get("engine", {}).get("version") == "0.3.0":
                    from bench.launch_history import observed_launch, report_launch
                    baseline, evidence = observed_launch(text, baseline)
                report = regression_budget.compare(baseline, data)
                if evidence:
                    report_launch(report, evidence)
            except (ValueError, OSError, ImportError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
                report = {"status": "fail", "hard_failures": [f"unreadable reference for {rel_disp}: {exc}"],
                          "investigations": [], "comparisons": [], "unavailable": []}
            res["regression_budget"] = {"base_sha": regression_sha, **report}
            for reason in report["hard_failures"]:
                res["hard_fails"].append(f"regression_budget: {reason}")
            for delta in report["investigations"]:
                res["soft_warns"].append(
                    f"regression_budget: investigate {delta['run']}.{delta['metric']} "
                    f"{delta['regression_percent']}% regression (limit {delta['limit_percent']}%)")
            if report["hard_failures"]:
                res["ok"] = False
                res["exit_code"] = 1
            for gap in report["unavailable"]:
                res["soft_warns"].append(f"regression_budget: incomplete comparison: {gap}")
            if (report["investigations"] or report["unavailable"]) and res["ok"]:
                res["exit_code"] = 2
            res["failing_gates"] = sorted({extract_gate_name(hf) for hf in res["hard_fails"]})
            res["warning_gates"] = sorted({extract_gate_name(sw) for sw in res["soft_warns"]})
        res_idx = len(results)
        results.append(res)
        if args.check_fingerprints and isinstance(data, dict):
            fp_collection_records.append((rel_in_root or fp.name, data, res_idx, effective_root or _REPO_ROOT))

    # Apply fingerprint verification via canonical verify_receipt_collection() for multi-file batches
    # (so uncleared Class E fails closed with exit 1 instead of soft exit 2), while keeping single-file
    # invocations reporting advisory exit 2 for performance_only_drift.
    if args.check_fingerprints and fp_collection_records:
        from tools.affected_benchmarks import verify_receipt_collection

        if len(fp_collection_records) == 1:
            rec_rel, rec_data, res_idx, eff_root = fp_collection_records[0]
            res = results[res_idx]
            fp_ver = verify_receipt_fingerprint(
                rec_data,
                repo_root=eff_root,
                filename=Path(rec_rel).name,
                receipt_rel=rec_rel,
            )
            if fp_ver.get("status") == "performance_only_drift":
                res["soft_warns"].append(
                    f"kernel_fingerprint_perf_drift: {fp_ver.get('error') or 'Class E performance_only_drift'}"
                )
                if res["ok"]:
                    res["exit_code"] = 2
                res["warning_gates"] = sorted({extract_gate_name(sw) for sw in res["soft_warns"]})
            elif not fp_ver["ok"]:
                gate_prefix = (
                    "numerics_fingerprint"
                    if fp_ver.get("status") == "numerics_drift"
                    else "kernel_fingerprint"
                )
                res["hard_fails"].append(f"{gate_prefix}: {fp_ver.get('error') or fp_ver.get('status')}")
                res["ok"] = False
                res["exit_code"] = 1
                res["failing_gates"] = sorted({extract_gate_name(hf) for hf in res["hard_fails"]})
        else:
            # Group by repo_root for collection-level Class E clearance
            by_root: dict[Path, list[tuple[str, dict[str, Any], int]]] = {}
            for rec_rel, rec_data, res_idx, eff_root in fp_collection_records:
                by_root.setdefault(eff_root, []).append((rec_rel, rec_data, res_idx))
            for eff_root, group in by_root.items():
                col = verify_receipt_collection(
                    [(r, d) for r, d, _ in group],
                    repo_root=eff_root,
                )
                idx_by_rel = {r.strip().replace("\\", "/").lstrip("./"): idx for r, _, idx in group}
                for citem in col.get("cleared_perf_drift") or []:
                    idx = idx_by_rel.get(citem["path"])
                    if idx is None:
                        continue
                    res = results[idx]
                    res["soft_warns"].append(
                        f"kernel_fingerprint_perf_drift: Class E cleared by {citem.get('cleared_by')} "
                        f"({citem.get('error') or 'performance_only_drift'})"
                    )
                    if res["ok"]:
                        res["exit_code"] = 2
                    res["warning_gates"] = sorted({extract_gate_name(sw) for sw in res["soft_warns"]})
                for citem in (col.get("blocking_perf_drift") or []) + (col.get("hard_failures") or []):
                    idx = idx_by_rel.get(citem["path"])
                    if idx is None:
                        continue
                    res = results[idx]
                    gate_prefix = (
                        "numerics_fingerprint"
                        if citem.get("status") == "numerics_drift"
                        else "kernel_fingerprint"
                    )
                    res["hard_fails"].append(f"{gate_prefix}: {citem.get('error') or citem.get('status')}")
                    res["ok"] = False
                    res["exit_code"] = 1
                    res["failing_gates"] = sorted({extract_gate_name(hf) for hf in res["hard_fails"]})

    failed = [r for r in results if not r["ok"]]
    warned = [r for r in results if r["ok"] and r["soft_warns"]]
    anchor_warned = [r for r in warned if r.get("anchor")]
    failures_by_gate = summarize_failures_by_gate(results)
    warnings_by_gate = summarize_warnings_by_gate(results)

    if failed:
        exit_code = 1
    elif warned:
        exit_code = 2
    else:
        exit_code = 0

    if args.as_json:
        payload = {
            "ok": len(failed) == 0,
            "exit_code": exit_code,
            "checked": len(results),
            "passed": len(results) - len(failed) - len(warned),
            "warned": len(warned),
            "anchor_warned": len(anchor_warned),
            "failed": len(failed),
            "failures_by_gate": failures_by_gate,
            "warnings_by_gate": warnings_by_gate,
            "results": results,
        }
        if regression_sha:
            budgets = [result["regression_budget"] for result in results if "regression_budget" in result]
            exempt_new = sorted(r["name"] for r in results if r.get("regression_exempt_new"))
            payload["regression_budget"] = {
                "base_sha": regression_sha, "profiles": len(budgets), "exempt_new": exempt_new,
                "unreadable": len(results) - len(budgets) - len(exempt_new),
                **{key: sum(len(r[key]) for r in budgets)
                   for key in ("comparisons", "investigations", "hard_failures", "unavailable")},
            }
            summary = payload["regression_budget"]
            summary["requires_review"] = bool(summary["investigations"] or summary["unavailable"])
            if summary["requires_review"] or summary["unreadable"]:
                payload["ok"] = False
        print(json.dumps(payload, indent=2))
    else:
        for r in results:
            tag = "FAIL" if not r["ok"] else ("WARN" if r["soft_warns"] else "PASS")
            meta = f"mode={r['mode']}, anchor={'yes' if r['anchor'] else 'no'}"
            w_str = f", warns={len(r['soft_warns'])}, waivers={len(r['waivers'])}" if (r["soft_warns"] or r["waivers"]) else ""
            print(f"[{tag}] {r['name']} ({meta}{w_str})")
            if "regression_budget" in r:
                report = r["regression_budget"]
                print(f"  Budget {report['status']} against {regression_sha} ({len(report['comparisons'])} metrics)")
                for msg in report["unavailable"]:
                    print(f"  [UNAVAILABLE] {msg}")
            for hf in r["hard_fails"]:
                print(f"  [HARD FAIL] {hf}")
            for sw in r["soft_warns"]:
                print(f"  [SOFT WARN] {sw}")
        if args.summary_by_gate:
            print("\n=== Failing Receipts by Gate ===")
            if not failures_by_gate:
                print("  (none)")
            else:
                for gate, rnames in failures_by_gate.items():
                    print(f"  {gate} ({len(rnames)}):")
                    for rn in rnames:
                        print(f"    - {rn}")
            if warnings_by_gate:
                print("\n=== Soft-Warning Receipts by Gate ===")
                for gate, rnames in warnings_by_gate.items():
                    print(f"  {gate} ({len(rnames)}):")
                    for rn in rnames:
                        print(f"    - {rn}")
        print(
            f"Validated {len(results)} receipt(s): "
            f"{len(results) - len(failed) - len(warned)} passed, {len(warned)} warned, {len(failed)} failed "
            f"(exit {exit_code})."
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
