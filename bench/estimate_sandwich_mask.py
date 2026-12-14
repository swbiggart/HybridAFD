#!/usr/bin/env python3
"""Optimal Mixed-Precision Sandwich & Layer-Mask Estimator (stdlib-only).

Given per-layer Leave-One-Out (LOO) KL sensitivity measurements (e.g. from an
offline per-layer quantizer/repacker or dual-quant mixed-precision probes),
solves the exact cardinality, 0/1 VRAM/latency knapsack, or Multiple-Choice
Knapsack Problem (MCKP, optionally cardinality-bounded) to estimate the optimal
high-precision layer mask `M*` under a first-order additive KL model anchored
to the actual probe direction:

  - `loo_quantize_one_from_teacher` (teacher-anchored):
      KL_pred(M) = sum_{l not in M} delta_kl_l = (sum_l delta_kl_l) - sum_{l in M} delta_kl_l
    (exact 0-error reproduction of every single-layer teacher-LOO probe).
  - `loo_promote_one_from_all_quant` (all-quant-anchored, requires `baseline_all_quant_kl`):
      KL_pred(M) = max(0, baseline_all_quant_kl - sum_{l in M} delta_kl_l)
    (exact 0-error reproduction of every single-layer promote-one probe).

Note on HybridAFD placement vs mixed-precision quantization:
  - Under exact-parity single-quant HybridAFD, moving a layer between CUDA and
    Metal does not change numerics (`delta_kl == 0`). Per-layer placement masks
    affect KL only in dual-quant mixed-precision setups where local and remote
    layers use different precisions, or when applied to offline mixed-precision
    checkpoint quantization.
  - In `models/catalog.json`, `--local-layer-mask` is accepted only by models
    declaring `supports_local_layer_mask: true` (e.g. `inkling2-*`). When
    `--model` is supplied, this tool reports catalog compatibility explicitly.

Also provides:
  - Direct apples-to-apples comparison at matched `K` against `prefix`,
    best `bookend` sandwich, and configurable mid-depth key-zone masks
    (default 22-38% depth).
  - Canonical mask formatting for HybridAFD (`--local-layer-mask` ranges and
    `0x...` hex bitmasks) plus pluggable external `--weight-rule` selectors.
  - LOO probe mask generation (`--emit-loo-masks`) for running an `O(L)` sweep.
  - Multi-layer additivity residual verification (`--verify-masks`).
  - Explicitly labeled unmeasured architectural priors (`--static-prior`).

Standalone benchmark schemas (independent of the main CLI registry):
  - Output: `hybridafd.sandwich_estimator.v1`
  - Input:  `hybridafd.layer_sensitivity.v1`
Python 3.9+ stdlib only.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "hybridafd.sandwich_estimator.v1"
SENSITIVITY_SCHEMA = "hybridafd.layer_sensitivity.v1"
DEFAULT_KEY_ZONE = (0.22, 0.38)
DEFAULT_RULE_TEMPLATE = "layers.{ranges}.{component}={form}"
DEFAULT_MAX_DP_STATES = 200_000
ALLOWED_PROBE_MODES = frozenset(
    {
        "loo_quantize_one_from_teacher",
        "loo_promote_one_from_all_quant",
        "fisher_h_out_proxy",
    }
)
RESERVED_BASELINE_NAMES = frozenset({"quant", "baseline", "base"})
REPO_ROOT = Path(__file__).resolve().parent.parent


class EstimatorError(ValueError):
    """Structured error carrying a typed code and deterministic CLI exit code."""

    def __init__(self, code: str, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code


def _val_eps(a: float, b: float = 0.0) -> float:
    return 1e-14 * max(abs(a), abs(b)) + 1e-18


def _fmt_kl(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val == 0.0:
        return "0.00000"
    if abs(val) < 1e-4:
        return f"{val:.4e}"
    return f"{val:.5f}"


def _fmt_kl_signed(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val == 0.0:
        return "+0.00000"
    if abs(val) < 1e-4:
        return f"{val:+.4e}"
    return f"{val:+.5f}"


def _require_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise EstimatorError("ERR_INVALID_ARGS", f"{name} must be an integer, got {val!r}")
    if val <= 0:
        raise EstimatorError("ERR_INVALID_ARGS", f"{name} must be >= 1, got {val}")
    return val


def _validate_layer_index(val: Any, num_layers: int, label: str = "layer") -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise EstimatorError("ERR_INVALID_ARGS", f"{label} index must be an int, got {val!r}")
    if val < 0 or val >= num_layers:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"{label} index {val} out of bounds [0, {num_layers - 1}]",
        )
    return val


# ---------------------------------------------------------------------------
# Canonical layer-mask parsing & formatting (aligned with cli/catalog.py)
# ---------------------------------------------------------------------------

def parse_layer_mask_spec(raw: str, num_layers: int) -> set[int]:
    """Parse hex ('0x...') or range/index list ('0-2,9-15') into layer indices."""
    s = raw.strip()
    if not s:
        return set()
    if s.lower().startswith("0x"):
        val = int(s, 16)
        if val < 0:
            raise ValueError(f"Negative layer mask: {raw!r}")
        if num_layers > 0 and (val >> num_layers) != 0:
            raise ValueError(
                f"Layer mask {raw!r} sets bits beyond layers 0..{num_layers - 1}"
            )
        return {i for i in range(num_layers) if (val >> i) & 1}
    out: set[int] = set()
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            pieces = tok.split("-")
            if len(pieces) != 2:
                raise ValueError(f"Invalid layer range {tok!r} in {raw!r}")
            lo, hi = int(pieces[0].strip()), int(pieces[1].strip())
            if lo < 0 or hi < lo or hi >= num_layers:
                raise ValueError(
                    f"Layer range {tok!r} out of bounds [0, {num_layers - 1}]"
                )
            out.update(range(lo, hi + 1))
        else:
            idx = int(tok)
            if idx < 0 or idx >= num_layers:
                raise ValueError(
                    f"Layer index {idx} out of bounds [0, {num_layers - 1}]"
                )
            out.add(idx)
    return out


def format_layer_mask_ranges(layers: set[int] | list[int]) -> str:
    """Compact sorted range notation (e.g. '0-2,9-15')."""
    if not layers:
        return ""
    s = sorted(set(int(x) for x in layers))
    ranges: list[str] = []
    start = prev = s[0]
    for x in s[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = x
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def format_layer_mask_hex(layers: set[int] | list[int], num_layers: int) -> str:
    """Fixed-width lowercase hex bitmask ('0x...')."""
    bits = 0
    for idx in layers:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ValueError(f"Layer index must be int, got {idx!r}")
        if idx < 0 or (num_layers > 0 and idx >= num_layers):
            raise ValueError(f"Layer index {idx} out of bounds [0, {num_layers - 1}]")
        bits |= 1 << idx
    hex_digits = max(1, (max(num_layers, 1) + 3) // 4)
    return f"0x{bits:0{hex_digits}x}"


def _key_zone_label(key_zone: tuple[float, float]) -> str:
    lo_pct = math.floor(key_zone[0] * 100.0 + 0.5)
    hi_pct = math.floor(key_zone[1] * 100.0 + 0.5)
    return f"platos_key_{lo_pct}_{hi_pct}"


def format_weight_rule(
    layers: set[int] | list[int],
    component: str = "moe.*",
    form: str = "native",
    template: str = DEFAULT_RULE_TEMPLATE,
) -> str | None:
    """Format an external per-layer weight selector rule (pluggable template)."""
    ranges = format_layer_mask_ranges(layers)
    if not ranges:
        return None
    try:
        return template.format(ranges=ranges, component=component, form=form)
    except (AttributeError, TypeError, KeyError, IndexError, ValueError) as exc:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Invalid --rule-template {template!r}: {exc} "
            "(allowed placeholders: {ranges}, {component}, {form}).",
        ) from exc


def plato_key_zone_indices(
    num_layers: int,
    key_zone: tuple[float, float] = DEFAULT_KEY_ZONE,
) -> list[int]:
    """Return layer indices inside the configured mid-depth key-zone band (default 22-38%).

    Uses deterministic half-up rounding (`math.floor(x + 0.5)`) instead of banker's rounding.
    """
    _require_positive_int(num_layers, "num_layers")
    lo_frac, hi_frac = key_zone
    if not (0.0 <= lo_frac <= hi_frac <= 1.0):
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"key_zone fractions must satisfy 0 <= lo <= hi <= 1, got {key_zone!r}",
        )
    lo = math.floor(lo_frac * num_layers + 0.5)
    hi = math.floor(hi_frac * num_layers + 0.5)
    lo = max(0, min(lo, num_layers - 1))
    hi = max(lo, min(hi, num_layers - 1))
    return list(range(lo, hi + 1))


def _count_contiguous_segments(sorted_layers: list[int]) -> int:
    if not sorted_layers:
        return 0
    segs = 1
    for i in range(1, len(sorted_layers)):
        if sorted_layers[i] != sorted_layers[i - 1] + 1:
            segs += 1
    return segs


def classify_mask_shape(
    layers: set[int] | list[int],
    num_layers: int,
    key_zone: tuple[float, float] = DEFAULT_KEY_ZONE,
) -> dict[str, Any]:
    """Classify the geometric shape of a selected layer mask."""
    _require_positive_int(num_layers, "num_layers")
    s = sorted(set(int(x) for x in layers))
    k = len(s)
    kz = set(plato_key_zone_indices(num_layers, key_zone))
    kz_covered = len(kz & set(s))
    kz_cov_ratio = (kz_covered / len(kz)) if kz else 0.0
    segments = _count_contiguous_segments(s)

    if k == 0:
        shape = "empty"
    elif k == num_layers:
        shape = "all"
    elif s == list(range(k)):
        shape = "prefix"
    elif s == list(range(num_layers - k, num_layers)):
        shape = "tail_only"
    elif segments == 1:
        # Single contiguous interior block (neither prefix nor tail)
        shape = "mid_block"
    else:
        # Check pure two-segment bookend: 0..a-1 and (L-b)..L-1
        lead = 0
        while lead < k and s[lead] == lead:
            lead += 1
        tail = 0
        while tail < (k - lead) and s[k - 1 - tail] == (num_layers - 1 - tail):
            tail += 1
        if lead > 0 and tail > 0 and (lead + tail == k):
            shape = "bookend_sandwich"
        elif kz_cov_ratio >= 0.70 and segments >= 2:
            shape = "platos_key_sandwich"
        else:
            shape = "selective_sparse"

    return {
        "shape": shape,
        "count": k,
        "segments": segments,
        "key_zone_layers": format_layer_mask_ranges(kz),
        "key_zone_covered": kz_covered,
        "key_zone_total": len(kz),
        "key_zone_coverage_pct": round(100.0 * kz_cov_ratio, 1),
    }


# ---------------------------------------------------------------------------
# Catalog metadata helpers (aligned with cli/catalog.py)
# ---------------------------------------------------------------------------

def lookup_catalog_model(slug: str, catalog_path: Path | None = None) -> dict[str, Any]:
    """Load backbone metadata for a catalog model slug."""
    path = catalog_path or (REPO_ROOT / "models" / "catalog.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data.get("models") if isinstance(data, dict) else data
    if isinstance(models, dict):
        entry = models.get(slug)
        if entry is None:
            raise EstimatorError(
                "ERR_UNSUPPORTED_MODEL",
                f"Model slug {slug!r} not found in {path}",
            )
        return entry
    for item in models or []:
        if isinstance(item, dict) and item.get("slug") == slug:
            return item
    raise EstimatorError("ERR_UNSUPPORTED_MODEL", f"Model slug {slug!r} not found in {path}")


def catalog_num_layers(model: dict[str, Any]) -> int:
    """Return total backbone layer count (matches cli.catalog.model_backbone_layers)."""
    arch = model.get("architecture") or {}
    for key in ("total_backbone_layers", "num_hidden_layers", "layers", "backbone_layers"):
        if arch.get(key) is not None:
            return _require_positive_int(int(arch[key]), f"catalog.{key}")
    if model.get("layers") is not None:
        return _require_positive_int(int(model["layers"]), "catalog.layers")
    raise EstimatorError(
        "ERR_CONFIG_NOT_FOUND",
        f"Could not determine layer count for catalog entry {model.get('slug')!r}",
    )


def catalog_moe_layer_indices(model: dict[str, Any]) -> list[int]:
    """Return sorted routed-MoE backbone layer indices (matches cli.catalog.model_moe_layer_indices)."""
    arch = model.get("architecture") or {}
    explicit = arch.get("moe_layer_indices")
    if isinstance(explicit, list) and explicit:
        return sorted(int(i) for i in explicit)
    pat = arch.get("hybrid_override_pattern")
    if isinstance(pat, str) and pat:
        return [i for i, ch in enumerate(pat) if ch == "E"]
    total = catalog_num_layers(model)
    dense = int(arch.get("dense_layers", 0) or 0)
    return list(range(dense, total))


def catalog_dense_layer_indices(model: dict[str, Any]) -> list[int]:
    """Return sorted non-MoE (dense/attention/Mamba) backbone layer indices."""
    total = catalog_num_layers(model)
    moe = set(catalog_moe_layer_indices(model))
    return [i for i in range(total) if i not in moe]


def catalog_leading_dense_layers(model: dict[str, Any]) -> list[int]:
    """Return explicit leading dense layers declared via architecture.dense_layers."""
    arch = model.get("architecture") or {}
    count = int(arch.get("dense_layers", 0) or 0)
    total = catalog_num_layers(model)
    return list(range(min(max(count, 0), total)))


def catalog_supports_local_layer_mask(model: dict[str, Any]) -> bool:
    return bool(model.get("supports_local_layer_mask", False))


def catalog_model_summary(model: dict[str, Any]) -> dict[str, Any]:
    total = catalog_num_layers(model)
    moe = catalog_moe_layer_indices(model)
    non_moe = catalog_dense_layer_indices(model)
    leading_dense = catalog_leading_dense_layers(model)
    return {
        "slug": str(model.get("slug") or "unknown"),
        "num_layers": total,
        "moe_layer_count": len(moe),
        "dense_layers": leading_dense,
        "non_moe_layers": non_moe,
        "supports_local_layer_mask": catalog_supports_local_layer_mask(model),
    }


# ---------------------------------------------------------------------------
# Sensitivity normalization & strict validation
# ---------------------------------------------------------------------------

def _as_float(val: Any, field: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise EstimatorError("ERR_INVALID_ARGS", f"Non-numeric {field}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise EstimatorError("ERR_INVALID_ARGS", f"Non-finite {field}: {val!r}")
    return f


def _extract_optional_bytes_gib(obj: dict[str, Any], field_prefix: str) -> tuple[float | None, bool]:
    if obj.get("extra_gib") is not None:
        v = _as_float(obj["extra_gib"], f"{field_prefix}.extra_gib")
        return v, True
    if obj.get("bytes_gib") is not None:
        v = _as_float(obj["bytes_gib"], f"{field_prefix}.bytes_gib")
        return v, True
    if obj.get("extra_bytes") is not None:
        v = _as_float(obj["extra_bytes"], f"{field_prefix}.extra_bytes") / (1024.0 ** 3)
        return v, True
    if obj.get("bytes") is not None:
        v = _as_float(obj["bytes"], f"{field_prefix}.bytes") / (1024.0 ** 3)
        return v, True
    return None, False


def _extract_optional_ms(obj: dict[str, Any], field_prefix: str) -> tuple[float | None, bool]:
    if obj.get("extra_ms") is not None:
        return _as_float(obj["extra_ms"], f"{field_prefix}.extra_ms"), True
    if obj.get("delta_ms") is not None:
        return _as_float(obj["delta_ms"], f"{field_prefix}.delta_ms"), True
    return None, False


def _identify_baseline_option(opts: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    """Identify the unique zero-cost baseline option by identity, never by sort position."""
    explicit_true = [o for o in opts if o["_explicit_baseline"] is True]
    if len(explicit_true) > 1:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Layer {idx} marks multiple options with is_baseline=true",
        )
    if len(explicit_true) == 1:
        base = explicit_true[0]
    else:
        named = [
            o
            for o in opts
            if o["_explicit_baseline"] is not False
            and o["name"].lower() in RESERVED_BASELINE_NAMES
        ]
        if len(named) > 1:
            raise EstimatorError(
                "ERR_INVALID_ARGS",
                f"Layer {idx} has multiple reserved baseline names ({[o['name'] for o in named]}); "
                "set 'is_baseline': true explicitly on one option.",
            )
        if len(named) == 1:
            base = named[0]
        else:
            zeros = [
                o
                for o in opts
                if o["_explicit_baseline"] is not False
                and (o["extra_gib"] is None or o["extra_gib"] == 0.0)
                and (o["extra_ms"] is None or o["extra_ms"] == 0.0)
                and o["delta_kl_saved"] == 0.0
            ]
            if len(zeros) == 1:
                base = zeros[0]
            elif len(zeros) > 1:
                raise EstimatorError(
                    "ERR_INVALID_ARGS",
                    f"Layer {idx} has ambiguous zero-cost baseline options ({[o['name'] for o in zeros]}); "
                    "set 'is_baseline': true explicitly on the baseline option.",
                )
            else:
                raise EstimatorError(
                    "ERR_INVALID_ARGS",
                    f"Layer {idx} has no zero-cost baseline option; include a baseline tier "
                    "(extra_gib=0, extra_ms=0, delta_kl_saved=0) or mark one with 'is_baseline': true.",
                )

    b_gib = 0.0 if base["extra_gib"] is None else base["extra_gib"]
    b_ms = 0.0 if base["extra_ms"] is None else base["extra_ms"]
    if abs(b_gib) > 1e-12 or abs(b_ms) > 1e-12 or abs(base["delta_kl_saved"]) > 1e-12:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Baseline option {base['name']!r} in layer {idx} must have "
            f"extra_gib=0, extra_ms=0, delta_kl_saved=0 (got gib={b_gib}, ms={b_ms}, dkl={base['delta_kl_saved']}).",
        )
    base["extra_gib"] = 0.0
    base["extra_ms"] = 0.0
    base["has_explicit_bytes"] = True
    base["has_explicit_ms"] = True
    return base


def normalize_sensitivity_data(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize and strictly validate simple or multi-option per-layer sensitivity JSON."""
    if not isinstance(raw, dict):
        raise EstimatorError("ERR_INVALID_ARGS", "Sensitivity payload must be a JSON object")

    warnings: list[str] = []

    raw_schema = raw.get("schema")
    if raw_schema is not None:
        if raw_schema != SENSITIVITY_SCHEMA:
            raise EstimatorError(
                "ERR_SCHEMA_INVALID",
                f"Unsupported sensitivity schema {raw_schema!r}; expected {SENSITIVITY_SCHEMA!r}",
            )
    else:
        warnings.append(
            f"Input JSON omitted 'schema'; expected {SENSITIVITY_SCHEMA!r}."
        )

    raw_probe_mode = raw.get("probe_mode")
    if raw_probe_mode is None or raw_probe_mode == "":
        probe_mode = "unspecified"
        warnings.append(
            "Input JSON omitted 'probe_mode'; using teacher-side additive anchor "
            "(set 'probe_mode' explicitly to 'loo_quantize_one_from_teacher' or "
            "'loo_promote_one_from_all_quant')."
        )
    else:
        if not isinstance(raw_probe_mode, str) or raw_probe_mode not in ALLOWED_PROBE_MODES:
            raise EstimatorError(
                "ERR_INVALID_ARGS",
                f"Unknown probe_mode {raw_probe_mode!r}; expected one of {sorted(ALLOWED_PROBE_MODES)}",
            )
        probe_mode = raw_probe_mode

    raw_layers = raw.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise EstimatorError(
            "ERR_INVALID_ARGS", "Sensitivity JSON must contain a non-empty 'layers' list"
        )

    by_idx: dict[int, dict[str, Any]] = {}
    max_idx = -1
    for entry in raw_layers:
        if not isinstance(entry, dict) or "layer" not in entry:
            raise EstimatorError("ERR_INVALID_ARGS", f"Invalid layer record: {entry!r}")
        raw_idx = entry["layer"]
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
            raise EstimatorError(
                "ERR_INVALID_ARGS", f"Layer index must be an integer, got {raw_idx!r}"
            )
        idx = raw_idx
        if idx < 0:
            raise EstimatorError("ERR_INVALID_ARGS", f"Negative layer index: {idx}")
        if idx in by_idx:
            raise EstimatorError("ERR_INVALID_ARGS", f"Duplicate sensitivity record for layer {idx}")
        max_idx = max(max_idx, idx)

        raw_opts = entry.get("options")
        if raw_opts is not None:
            if not isinstance(raw_opts, list) or not raw_opts:
                raise EstimatorError(
                    "ERR_INVALID_ARGS", f"Layer {idx} 'options' must be a non-empty list"
                )
            opts: list[dict[str, Any]] = []
            seen_names: set[str] = set()
            for o in raw_opts:
                if not isinstance(o, dict) or "name" not in o or not isinstance(o["name"], str) or not o["name"].strip():
                    raise EstimatorError("ERR_INVALID_ARGS", f"Invalid option in layer {idx}: {o!r}")
                oname = o["name"].strip()
                if oname in seen_names:
                    raise EstimatorError(
                        "ERR_INVALID_ARGS",
                        f"Duplicate option name {oname!r} in layer {idx}",
                    )
                seen_names.add(oname)
                raw_ib = o.get("is_baseline")
                if raw_ib is not None and not isinstance(raw_ib, bool):
                    raise EstimatorError(
                        "ERR_INVALID_ARGS",
                        f"Option {oname!r} in layer {idx} has non-boolean is_baseline={raw_ib!r}",
                    )
                extra_gib, has_bytes = _extract_optional_bytes_gib(o, f"layer[{idx}].{oname}")
                extra_ms, has_ms = _extract_optional_ms(o, f"layer[{idx}].{oname}")
                raw_kl = (
                    o["delta_kl_saved"]
                    if o.get("delta_kl_saved") is not None
                    else o.get("delta_kl")
                )
                if raw_kl is None:
                    if raw_ib is True or oname.lower() in RESERVED_BASELINE_NAMES:
                        raw_kl = 0.0
                    else:
                        raise EstimatorError(
                            "ERR_INVALID_ARGS",
                            f"Layer {idx} option {oname!r} is missing 'delta_kl_saved' / 'delta_kl'.",
                        )
                kl_saved = _as_float(raw_kl, f"layer[{idx}].{oname}.delta_kl_saved")
                if extra_gib is not None and extra_gib < 0.0:
                    raise EstimatorError(
                        "ERR_INVALID_ARGS",
                        f"Negative byte cost in layer {idx} option {oname!r}: {extra_gib}",
                    )
                if extra_ms is not None and extra_ms < 0.0:
                    raise EstimatorError(
                        "ERR_INVALID_ARGS",
                        f"Negative latency cost in layer {idx} option {oname!r}: {extra_ms}",
                    )
                opts.append(
                    {
                        "name": oname,
                        "delta_kl_saved": kl_saved,
                        "extra_gib": extra_gib,
                        "extra_ms": extra_ms,
                        "has_explicit_bytes": has_bytes,
                        "has_explicit_ms": has_ms,
                        "_explicit_baseline": raw_ib,
                    }
                )
            base_opt = _identify_baseline_option(opts, idx)
            non_base: list[dict[str, Any]] = []
            for o in opts:
                o["is_baseline"] = o is base_opt
                o.pop("_explicit_baseline", None)
                if not o["is_baseline"]:
                    non_base.append(o)
            non_base.sort(
                key=lambda x: (
                    x["extra_gib"] if x["extra_gib"] is not None else -1.0,
                    x["extra_ms"] if x["extra_ms"] is not None else -1.0,
                    -x["delta_kl_saved"],
                    x["name"],
                )
            )
            ordered_opts = [base_opt] + non_base
            if non_base:
                best_prom = max(
                    non_base,
                    key=lambda x: (
                        x["delta_kl_saved"],
                        -(x["extra_gib"] if x["extra_gib"] is not None else 0.0),
                        -(x["extra_ms"] if x["extra_ms"] is not None else 0.0),
                        x["name"],
                    ),
                )
                dkl = best_prom["delta_kl_saved"]
                bgib = best_prom["extra_gib"]
                dms = best_prom["extra_ms"]
                has_bytes_layer = best_prom["has_explicit_bytes"]
                has_ms_layer = best_prom["has_explicit_ms"]
            else:
                dkl = 0.0
                bgib = 0.0
                dms = 0.0
                has_bytes_layer = True
                has_ms_layer = True
            baseline_name = base_opt["name"]
            has_promoted_option = bool(non_base)
        else:
            raw_kl = (
                entry["delta_kl"]
                if entry.get("delta_kl") is not None
                else entry.get("delta_kl_saved")
            )
            if raw_kl is None:
                raise EstimatorError(
                    "ERR_INVALID_ARGS",
                    f"Layer {idx} is missing 'delta_kl' / 'delta_kl_saved' (or 'options').",
                )
            dkl = _as_float(raw_kl, f"layer[{idx}].delta_kl")
            bgib, has_bytes_layer = _extract_optional_bytes_gib(entry, f"layer[{idx}]")
            dms, has_ms_layer = _extract_optional_ms(entry, f"layer[{idx}]")
            if bgib is not None and bgib < 0.0:
                raise EstimatorError("ERR_INVALID_ARGS", f"Negative byte cost in layer {idx}: {bgib}")
            if dms is not None and dms < 0.0:
                raise EstimatorError("ERR_INVALID_ARGS", f"Negative latency cost in layer {idx}: {dms}")
            ordered_opts = [
                {
                    "name": "quant",
                    "delta_kl_saved": 0.0,
                    "extra_gib": 0.0,
                    "extra_ms": 0.0,
                    "has_explicit_bytes": True,
                    "has_explicit_ms": True,
                    "is_baseline": True,
                },
                {
                    "name": "promoted",
                    "delta_kl_saved": dkl,
                    "extra_gib": bgib,
                    "extra_ms": dms,
                    "has_explicit_bytes": has_bytes_layer,
                    "has_explicit_ms": has_ms_layer,
                    "is_baseline": False,
                },
            ]
            baseline_name = "quant"
            has_promoted_option = True

        by_idx[idx] = {
            "layer": idx,
            "measured": True,
            "has_promoted_option": has_promoted_option,
            "baseline_name": baseline_name,
            "delta_kl": dkl,
            "bytes_gib": bgib,
            "delta_ms": dms,
            "has_explicit_bytes": has_bytes_layer,
            "has_explicit_ms": has_ms_layer,
            "kind": str(entry.get("kind") or "layer"),
            "options": ordered_opts,
        }

    raw_num_layers = raw.get("num_layers")
    if raw_num_layers is not None:
        num_layers = _require_positive_int(raw_num_layers, "num_layers")
    else:
        num_layers = max_idx + 1
    if num_layers <= max_idx:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"num_layers={num_layers} is <= max layer index {max_idx}",
        )

    ordered: list[dict[str, Any]] = []
    unmeasured_indices: list[int] = []
    for i in range(num_layers):
        if i in by_idx:
            ordered.append(by_idx[i])
        else:
            unmeasured_indices.append(i)
            ordered.append(
                {
                    "layer": i,
                    "measured": False,
                    "has_promoted_option": False,
                    "baseline_name": "quant",
                    "delta_kl": 0.0,
                    "bytes_gib": None,
                    "delta_ms": None,
                    "has_explicit_bytes": False,
                    "has_explicit_ms": False,
                    "kind": "unmeasured",
                    "options": [
                        {
                            "name": "quant",
                            "delta_kl_saved": 0.0,
                            "extra_gib": 0.0,
                            "extra_ms": 0.0,
                            "has_explicit_bytes": True,
                            "has_explicit_ms": True,
                            "is_baseline": True,
                        }
                    ],
                }
            )

    if unmeasured_indices:
        warnings.append(
            f"Partial sensitivity data: {len(by_idx)}/{num_layers} layers measured; "
            f"{len(unmeasured_indices)} unmeasured layers ({format_layer_mask_ranges(unmeasured_indices)}) "
            "are excluded from promotion."
        )

    raw_baseline_kl = raw.get("baseline_all_quant_kl")
    measured_all_quant_kl: float | None = None
    if raw_baseline_kl is not None:
        measured_all_quant_kl = _as_float(raw_baseline_kl, "baseline_all_quant_kl")
        if measured_all_quant_kl < 0.0:
            raise EstimatorError(
                "ERR_INVALID_ARGS",
                f"Negative baseline_all_quant_kl is invalid: {measured_all_quant_kl}",
            )

    sum_loo_delta_kl = sum(e["delta_kl"] for e in ordered if e["measured"])
    global_additivity_gap: float | None = None
    global_additivity_ratio: float | None = None

    if probe_mode == "loo_promote_one_from_all_quant":
        if measured_all_quant_kl is None:
            raise EstimatorError(
                "ERR_INVALID_ARGS",
                "probe_mode='loo_promote_one_from_all_quant' requires an explicit non-negative "
                "'baseline_all_quant_kl' measurement.",
            )
        anchor_mode = "all_quant_loo"
        anchor_kl = measured_all_quant_kl
        global_additivity_gap = measured_all_quant_kl - sum_loo_delta_kl
        if abs(sum_loo_delta_kl) > 1e-12:
            global_additivity_ratio = measured_all_quant_kl / sum_loo_delta_kl
        overshoot_layers = [
            e["layer"]
            for e in ordered
            if e["measured"]
            and e["delta_kl"] > measured_all_quant_kl + _val_eps(e["delta_kl"], measured_all_quant_kl)
        ]
        if overshoot_layers:
            warnings.append(
                f"Promote-one anomaly: layer(s) {format_layer_mask_ranges(overshoot_layers)} have "
                f"single-layer delta_kl > baseline_all_quant_kl={measured_all_quant_kl:.6g}."
            )
        if measured_all_quant_kl < sum_loo_delta_kl - _val_eps(measured_all_quant_kl, sum_loo_delta_kl):
            warnings.append(
                f"Sub-additive overlap detected: sum(delta_kl)={sum_loo_delta_kl:.6g} exceeds "
                f"baseline_all_quant_kl={measured_all_quant_kl:.6g}; large masks may extrapolate below 0."
            )
    else:
        anchor_mode = "teacher_loo"
        anchor_kl = sum_loo_delta_kl
        if probe_mode == "fisher_h_out_proxy":
            warnings.append(
                "probe_mode='fisher_h_out_proxy' uses proxy sensitivity units rather than exact KL divergence; "
                "predicted_kl values represent proxy units."
            )
        if sum_loo_delta_kl < -1e-18:
            warnings.append(
                f"Sum of measured LOO delta_kl is negative ({sum_loo_delta_kl:.6g}); "
                "teacher-side anchor_kl is negative."
            )
        if measured_all_quant_kl is not None:
            global_additivity_gap = measured_all_quant_kl - sum_loo_delta_kl
            if abs(sum_loo_delta_kl) > 1e-12:
                global_additivity_ratio = measured_all_quant_kl / sum_loo_delta_kl
            scale = max(abs(measured_all_quant_kl), abs(sum_loo_delta_kl), 1e-12)
            if abs(global_additivity_gap) > 0.10 * scale:
                warnings.append(
                    f"Global additivity gap: measured baseline_all_quant_kl={measured_all_quant_kl:.6g} vs "
                    f"sum(LOO delta_kl)={sum_loo_delta_kl:.6g} (gap={global_additivity_gap:+.6g}). "
                    "Predictions stay anchored to sum(LOO delta_kl) so teacher-LOO probes reproduce identically; "
                    "inspect scaled_predicted_kl for globally rescaled estimates."
                )

    all_measured_have_bytes = all(
        e["has_explicit_bytes"] for e in ordered if e["measured"]
    )
    all_measured_have_ms = all(
        e["has_explicit_ms"] for e in ordered if e["measured"]
    )

    return {
        "model": str(raw.get("model") or "unknown"),
        "num_layers": num_layers,
        "probe_mode": probe_mode,
        "anchor_mode": anchor_mode,
        "anchor_kl": anchor_kl,
        "sum_loo_delta_kl": sum_loo_delta_kl,
        "measured_all_quant_kl": measured_all_quant_kl,
        "baseline_all_quant_kl": (
            measured_all_quant_kl if measured_all_quant_kl is not None else sum_loo_delta_kl
        ),
        "global_additivity_gap": global_additivity_gap,
        "global_additivity_ratio": global_additivity_ratio,
        "layers": ordered,
        "measured_layer_count": len(by_idx),
        "unmeasured_layers": unmeasured_indices,
        "all_measured_have_bytes": all_measured_have_bytes,
        "all_measured_have_ms": all_measured_have_ms,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Additive KL scoring & reference mask builders
# ---------------------------------------------------------------------------

def _score_additive_kl(norm: dict[str, Any], kl_saved: float) -> dict[str, Any]:
    """Compute unrounded float64 additive KL predictions anchored to norm['anchor_mode']."""
    anchor_kl = norm["anchor_kl"]
    pred_unclamped = anchor_kl - kl_saved
    clamped = pred_unclamped < -_val_eps(anchor_kl, kl_saved)
    pred_kl = 0.0 if (clamped or pred_unclamped < 0.0) else pred_unclamped

    if anchor_kl > 1e-18:
        unclamped_pct = 100.0 * kl_saved / anchor_kl
        pct_saved: float | None = None if clamped else unclamped_pct
    else:
        unclamped_pct = None
        pct_saved = None

    scaled_pred_kl: float | None = None
    if (
        norm["anchor_mode"] == "teacher_loo"
        and norm["measured_all_quant_kl"] is not None
        and norm["global_additivity_ratio"] is not None
    ):
        scaled_pred_kl = pred_kl * norm["global_additivity_ratio"]

    return {
        "predicted_kl_saved": kl_saved,
        "predicted_kl_unclamped": pred_unclamped,
        "predicted_kl": pred_kl,
        "clamped_below_zero": clamped,
        "pct_of_baseline_kl_saved": pct_saved,
        "unclamped_pct_of_anchor_kl_saved": unclamped_pct,
        "scaled_predicted_kl": scaled_pred_kl,
    }


def evaluate_binary_mask(
    norm: dict[str, Any],
    selected: set[int] | list[int],
    *,
    name: str = "mask",
    component: str = "moe.*",
    form: str = "native",
    rule_template: str = DEFAULT_RULE_TEMPLATE,
    key_zone: tuple[float, float] = DEFAULT_KEY_ZONE,
) -> dict[str, Any]:
    """Score a binary layer mask under the anchored additive LOO KL model (unrounded float64)."""
    num_layers = norm["num_layers"]
    layers_meta = norm["layers"]
    sel = sorted(set(_validate_layer_index(i, num_layers, "mask layer") for i in selected))
    kl_saved = sum(layers_meta[i]["delta_kl"] for i in sel)

    if (bool(sel) or norm["all_measured_have_bytes"]) and all(
        layers_meta[i]["has_explicit_bytes"] for i in sel
    ):
        extra_gib: float | None = sum(float(layers_meta[i]["bytes_gib"] or 0.0) for i in sel)
        cost_unit = "gib"
    else:
        extra_gib = None
        cost_unit = "layer_count"

    if (bool(sel) or norm["all_measured_have_ms"]) and all(
        layers_meta[i]["has_explicit_ms"] for i in sel
    ):
        extra_ms: float | None = sum(float(layers_meta[i]["delta_ms"] or 0.0) for i in sel)
    else:
        extra_ms = None

    scores = _score_additive_kl(norm, kl_saved)
    return {
        "name": name,
        "k": len(sel),
        "layers": sel,
        "mask_ranges": format_layer_mask_ranges(sel),
        "mask_hex": format_layer_mask_hex(sel, num_layers),
        "weight_rule": format_weight_rule(
            sel, component=component, form=form, template=rule_template
        ),
        **scores,
        "extra_gib": extra_gib,
        "extra_ms": extra_ms,
        "cost_unit": cost_unit,
        "geometry": classify_mask_shape(sel, num_layers, key_zone=key_zone),
    }


def build_platos_key_mask(
    num_layers: int,
    k: int,
    *,
    pin_layers: set[int] | None = None,
    exclude_layers: set[int] | None = None,
    include_entry_layers: bool = True,
    key_zone: tuple[float, float] = DEFAULT_KEY_ZONE,
) -> list[int]:
    """Build a deterministic mid-depth key-zone mask of cardinality K.

    Priority order (consistent whether or not explicit pins are supplied):
      1. Explicit `pin_layers` (required)
      2. Entry layers `{0, 1}` if `include_entry_layers=True` and `k >= 4`
      3. Layers inside `key_zone` (default 22-38% depth), closest to band center first
      4. Outward expansion from `key_zone` center
    """
    _require_positive_int(num_layers, "num_layers")
    if k < 0 or k > num_layers:
        raise EstimatorError("ERR_INVALID_ARGS", f"K={k} out of range [0, {num_layers}]")
    if k == 0:
        if pin_layers:
            raise EstimatorError("ERR_INVALID_ARGS", f"Pinned layer count {len(pin_layers)} exceeds K=0")
        return []
    excl = {_validate_layer_index(i, num_layers, "exclude") for i in (exclude_layers or ())}
    pins = {_validate_layer_index(i, num_layers, "pin") for i in (pin_layers or ())}
    if pins & excl:
        raise EstimatorError("ERR_INVALID_ARGS", f"Layers both pinned and excluded: {sorted(pins & excl)}")
    if len(pins) > k:
        raise EstimatorError("ERR_INVALID_ARGS", f"Pinned layer count {len(pins)} exceeds target K={k}")
    avail_count = num_layers - len(excl)
    if avail_count < k:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Only {avail_count} layers available after exclusions; cannot build K={k} mask",
        )

    sel: set[int] = set(pins)
    if include_entry_layers and k >= 4:
        for idx in (0, 1):
            if idx < num_layers and idx not in excl and len(sel) < k:
                sel.add(idx)

    kz = plato_key_zone_indices(num_layers, key_zone)
    center = 0.5 * (kz[0] + kz[-1]) if kz else 0.30 * num_layers
    for idx in sorted(kz, key=lambda i: (abs(i - center), i)):
        if len(sel) >= k:
            break
        if idx not in excl:
            sel.add(idx)

    remaining = [i for i in range(num_layers) if i not in sel and i not in excl]
    remaining.sort(key=lambda i: (abs(i - center), i))
    for idx in remaining:
        if len(sel) >= k:
            break
        sel.add(idx)

    return sorted(sel)


# ---------------------------------------------------------------------------
# Exact Cardinality Solver (uniform-budget top-K) + Baseline Comparison
# ---------------------------------------------------------------------------

def solve_exact_k(
    norm: dict[str, Any],
    k: int,
    *,
    pin_layers: set[int] | None = None,
    exclude_layers: set[int] | None = None,
    component: str = "moe.*",
    form: str = "native",
    rule_template: str = DEFAULT_RULE_TEMPLATE,
    key_zone: tuple[float, float] = DEFAULT_KEY_ZONE,
) -> dict[str, Any]:
    """Select exact top-K measured layers maximizing additive delta_kl and compare baselines."""
    num_layers = norm["num_layers"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 0 or k > num_layers:
        raise EstimatorError("ERR_INVALID_ARGS", f"K={k} out of range [0, {num_layers}]")
    excl = {_validate_layer_index(i, num_layers, "exclude") for i in (exclude_layers or ())}
    pins = {_validate_layer_index(i, num_layers, "pin") for i in (pin_layers or ())}
    if pins & excl:
        raise EstimatorError("ERR_INVALID_ARGS", f"Layers both pinned and excluded: {sorted(pins & excl)}")
    if len(pins) > k:
        raise EstimatorError("ERR_INVALID_ARGS", f"Pinned layers ({len(pins)}) exceed K={k}")

    for idx in sorted(pins):
        entry = norm["layers"][idx]
        if not entry["measured"] or not entry["has_promoted_option"]:
            raise EstimatorError(
                "ERR_INVALID_ARGS",
                f"Pinned layer {idx} is unmeasured or has no promoted option.",
            )

    unmeasured = {e["layer"] for e in norm["layers"] if not e["measured"] or not e["has_promoted_option"]}
    effective_excl = excl | unmeasured

    avail = [
        entry
        for entry in norm["layers"]
        if entry["layer"] not in pins and entry["layer"] not in effective_excl
    ]
    if len(pins) + len(avail) < k:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Only {len(pins) + len(avail)} eligible measured layers available after exclusions; "
            f"cannot pick K={k}.",
        )

    need = k - len(pins)
    # Deterministic: highest delta_kl first, tie-break by lower layer index
    ranked = sorted(avail, key=lambda x: (-x["delta_kl"], x["layer"]))
    opt_layers = sorted(pins | {x["layer"] for x in ranked[:need]})
    opt_eval = evaluate_binary_mask(
        norm,
        opt_layers,
        name="optimal_exact_k",
        component=component,
        form=form,
        rule_template=rule_template,
        key_zone=key_zone,
    )

    avail_rem_idx = [e["layer"] for e in avail]
    prefix_layers = sorted(pins | set(avail_rem_idx[:need]))
    prefix_name = "prefix" if prefix_layers == list(range(k)) else "prefix_constrained"
    prefix_eval = evaluate_binary_mask(
        norm,
        prefix_layers,
        name=prefix_name,
        component=component,
        form=form,
        rule_template=rule_template,
        key_zone=key_zone,
    )

    plato_layers = build_platos_key_mask(
        num_layers,
        k,
        pin_layers=pins,
        exclude_layers=effective_excl,
        include_entry_layers=True,
        key_zone=key_zone,
    )
    plato_eval = evaluate_binary_mask(
        norm,
        plato_layers,
        name=_key_zone_label(key_zone),
        component=component,
        form=form,
        rule_template=rule_template,
        key_zone=key_zone,
    )

    # Sweep all valid bookend sandwiches honoring pins, exclusions, and unmeasured layers
    best_bookend_eval: dict[str, Any] | None = None
    if need >= 2 and need < len(avail_rem_idx):
        for tail_b in range(1, need):
            lead_a = need - tail_b
            cand = sorted(pins | set(avail_rem_idx[:lead_a]) | set(avail_rem_idx[-tail_b:]))
            pure_cand = list(range(0, lead_a)) + list(range(num_layers - tail_b, num_layers))
            bname = (
                f"bookend_{lead_a}+{tail_b}"
                if (not pins and cand == pure_cand)
                else f"bookend_constrained_{lead_a}+{tail_b}"
            )
            ev = evaluate_binary_mask(
                norm,
                cand,
                name=bname,
                component=component,
                form=form,
                rule_template=rule_template,
                key_zone=key_zone,
            )
            if best_bookend_eval is None or (
                ev["predicted_kl_saved"]
                > best_bookend_eval["predicted_kl_saved"]
                + _val_eps(ev["predicted_kl_saved"], best_bookend_eval["predicted_kl_saved"])
            ):
                best_bookend_eval = ev

    def _delta_vs(ref: dict[str, Any] | None) -> dict[str, Any] | None:
        if ref is None:
            return None
        diff = opt_eval["predicted_kl_saved"] - ref["predicted_kl_saved"]
        if ref["clamped_below_zero"] or ref["predicted_kl_unclamped"] <= 1e-18:
            rel_pct: float | None = None
        else:
            rel_pct = 100.0 * (ref["predicted_kl"] - opt_eval["predicted_kl"]) / ref["predicted_kl"]
        anchor_kl = norm["anchor_kl"]
        pct_anchor_gain = (100.0 * diff / anchor_kl) if anchor_kl > 1e-18 else None
        return {
            "ref_name": ref["name"],
            "extra_kl_saved": diff,
            "predicted_kl_reduction_pct": rel_pct,
            "pct_of_anchor_kl_gain": pct_anchor_gain,
            "ref_clamped_below_zero": ref["clamped_below_zero"],
            "opt_clamped_below_zero": opt_eval["clamped_below_zero"],
        }

    return {
        "k": k,
        "optimal": opt_eval,
        "baselines": {
            "prefix": prefix_eval,
            "best_bookend": best_bookend_eval,
            "platos_key": plato_eval,
        },
        "advantage_vs_prefix": _delta_vs(prefix_eval),
        "advantage_vs_best_bookend": _delta_vs(best_bookend_eval),
        "advantage_vs_platos_key": _delta_vs(plato_eval),
    }


# ---------------------------------------------------------------------------
# Exact Pareto-Pruned Budget Knapsack (0/1 & Multi-Choice, 1D/2D + Optional max_layers)
# ---------------------------------------------------------------------------

# State tuple: (val, exact_mem, exact_ms, cons_path_node)
# cons_path_node is either None or (prev_node, layer_idx, tier_name) for O(1) transitions.
_DpState = tuple[float, float, float, Any]


def _unwind_path(node: Any) -> tuple[tuple[int, str], ...]:
    out: list[tuple[int, str]] = []
    cur = node
    while cur is not None:
        prev, idx, name = cur
        out.append((idx, name))
        cur = prev
    out.reverse()
    return tuple(out)


def _path_tie_key(node: Any) -> tuple[tuple[int, ...], tuple[tuple[int, str], ...]]:
    """Prefer lexicographically smaller layer index tuples (matching solve_exact_k)."""
    path = _unwind_path(node)
    return (tuple(idx for idx, _ in path), path)


def _prune_pareto_states(
    states: dict[tuple[float, float], _DpState],
    *,
    is_1d: bool,
) -> dict[tuple[float, float], _DpState]:
    """Exact Pareto pruning: remove any state dominated in (mem, ms) with <= value.

    Uses C-sorted unique (mem, ms) keys with O(S log S) bisect-indexed skyline
    maintenance for 2D and O(S log S) scalar sweep for 1D.
    """
    if len(states) <= 1:
        return states

    if is_1d:
        kept: dict[tuple[float, float], _DpState] = {}
        best_v: float | None = None
        for key, st in sorted(states.items()):
            val = st[0]
            if best_v is not None and best_v >= val - _val_eps(val, best_v):
                continue
            best_v = val
            kept[key] = st
        return kept

    kept = {}
    sky_t: list[float] = []
    sky_v: list[float] = []
    bisect_right = bisect.bisect_right
    for key, st in sorted(states.items()):
        rt = key[1]
        val = st[0]
        # All skyline entries at index < pos have rt_prev <= rt AND rm_prev <= rm.
        pos = bisect_right(sky_t, rt)
        if pos > 0:
            v_prev = sky_v[pos - 1]
            if v_prev >= val - (1e-14 * max(abs(val), abs(v_prev)) + 1e-18):
                continue
        kept[key] = st
        ins_lo = pos - 1 if (pos > 0 and sky_t[pos - 1] == rt) else pos
        end = bisect_right(sky_v, val, lo=pos)
        sky_t[ins_lo:end] = [rt]
        sky_v[ins_lo:end] = [val]
    return kept


def solve_budget_knapsack(
    norm: dict[str, Any],
    *,
    budget_gib: float | None = None,
    max_delta_ms: float | None = None,
    max_layers: int | None = None,
    pin_layers: set[int] | None = None,
    exclude_layers: set[int] | None = None,
    max_dp_states: int = DEFAULT_MAX_DP_STATES,
    component: str = "moe.*",
    form: str = "native",
    rule_template: str = DEFAULT_RULE_TEMPLATE,
    key_zone: tuple[float, float] = DEFAULT_KEY_ZONE,
) -> dict[str, Any]:
    """Exact 0/1 or Multiple-Choice Knapsack over VRAM (GiB), latency (ms), and optional max_layers."""
    if budget_gib is None and max_delta_ms is None:
        raise EstimatorError("ERR_INVALID_ARGS", "Provide at least one of budget_gib or max_delta_ms")
    if budget_gib is not None:
        budget_gib = _as_float(budget_gib, "budget_gib")
        if budget_gib < 0.0:
            raise EstimatorError("ERR_INVALID_ARGS", f"Negative budget_gib: {budget_gib}")
    if max_delta_ms is not None:
        max_delta_ms = _as_float(max_delta_ms, "max_delta_ms")
        if max_delta_ms < 0.0:
            raise EstimatorError("ERR_INVALID_ARGS", f"Negative max_delta_ms: {max_delta_ms}")
    if max_layers is not None:
        if isinstance(max_layers, bool) or not isinstance(max_layers, int) or max_layers < 0:
            raise EstimatorError("ERR_INVALID_ARGS", f"max_layers must be a non-negative int, got {max_layers!r}")
    _require_positive_int(max_dp_states, "max_dp_states")

    num_layers = norm["num_layers"]
    pins = {_validate_layer_index(i, num_layers, "pin") for i in (pin_layers or ())}
    excl = {_validate_layer_index(i, num_layers, "exclude") for i in (exclude_layers or ())}
    if pins & excl:
        raise EstimatorError("ERR_INVALID_ARGS", f"Layers both pinned and excluded: {sorted(pins & excl)}")
    if max_layers is not None and len(pins) > max_layers:
        return {
            "feasible": False,
            "reason": f"Pinned layer count ({len(pins)}) exceeds max_layers={max_layers}",
            "budget_gib": budget_gib,
            "max_delta_ms": max_delta_ms,
            "max_layers": max_layers,
        }

    # Validate pins & explicit costs BEFORE running DP (fail closed!)
    for entry in norm["layers"]:
        idx = entry["layer"]
        opts = entry["options"]
        if idx in pins:
            if not entry["measured"]:
                raise EstimatorError(
                    "ERR_INVALID_ARGS",
                    f"Pinned layer {idx} is unmeasured and has no promoted options.",
                )
            promoted = [o for o in opts if not o["is_baseline"]]
            if not promoted:
                raise EstimatorError(
                    "ERR_INVALID_ARGS",
                    f"Pinned layer {idx} has no non-baseline promoted options.",
                )
        if idx in excl or not entry["measured"]:
            continue
        check_opts = [o for o in opts if not o["is_baseline"]] if idx in pins else opts
        if budget_gib is not None:
            for o in check_opts:
                if not o["has_explicit_bytes"] or o["extra_gib"] is None:
                    raise EstimatorError(
                        "ERR_INVALID_ARGS",
                        f"Cannot solve --budget-gib knapsack: layer {idx} option {o['name']!r} "
                        "lacks explicit bytes_gib / extra_gib.",
                    )
        if max_delta_ms is not None:
            for o in check_opts:
                if not o["has_explicit_ms"] or o["extra_ms"] is None:
                    raise EstimatorError(
                        "ERR_INVALID_ARGS",
                        f"Cannot solve --max-delta-ms knapsack: layer {idx} option {o['name']!r} "
                        "lacks explicit delta_ms / extra_ms.",
                    )

    cap_mem = budget_gib
    cap_ms = max_delta_ms
    cap_mem_lim = (cap_mem + 1e-12) if cap_mem is not None else None
    cap_ms_lim = (cap_ms + 1e-12) if cap_ms is not None else None
    is_1d = (cap_mem is None) or (cap_ms is None)

    # states_by_cnt maps promoted_count -> {(rm, rt): (val, exact_m, exact_t, cons_node)}
    # When max_layers is None, everything stays in bucket 0.
    states_by_cnt: dict[int, dict[tuple[float, float], _DpState]] = {
        0: {(0.0, 0.0): (0.0, 0.0, 0.0, None)}
    }

    for entry in norm["layers"]:
        idx = entry["layer"]
        opts = entry["options"]
        if idx in excl or not entry["measured"]:
            cand_opts = [o for o in opts if o["is_baseline"]]
        elif idx in pins:
            cand_opts = [o for o in opts if not o["is_baseline"]]
        else:
            cand_opts = opts

        opt_tuples = [
            (
                not o["is_baseline"],
                float(o["extra_gib"]) if cap_mem is not None else 0.0,
                float(o["extra_ms"]) if cap_ms is not None else 0.0,
                o["delta_kl_saved"],
                o["name"],
            )
            for o in cand_opts
        ]

        nxt_by_cnt: dict[int, dict[tuple[float, float], _DpState]] = {}
        for cnt, bucket in states_by_cnt.items():
            for is_prom, og, ot, ok, oname in opt_tuples:
                ncnt = (cnt + (1 if is_prom else 0)) if max_layers is not None else 0
                if max_layers is not None and ncnt > max_layers:
                    continue
                dest = nxt_by_cnt.get(ncnt)
                if dest is None:
                    dest = {}
                    nxt_by_cnt[ncnt] = dest
                for cur_v, cur_m, cur_t, cur_p in bucket.values():
                    nm = cur_m + og if cap_mem_lim is not None else 0.0
                    if cap_mem_lim is not None and nm > cap_mem_lim:
                        continue
                    nt = cur_t + ot if cap_ms_lim is not None else 0.0
                    if cap_ms_lim is not None and nt > cap_ms_lim:
                        continue
                    nv = cur_v + ok
                    key = (round(nm, 12), round(nt, 12))
                    prev = dest.get(key)
                    if prev is None:
                        dest[key] = (nv, nm, nt, (cur_p, idx, oname) if is_prom else cur_p)
                    else:
                        pv = prev[0]
                        veps = 1e-14 * max(abs(nv), abs(pv)) + 1e-18
                        if nv > pv + veps:
                            dest[key] = (nv, nm, nt, (cur_p, idx, oname) if is_prom else cur_p)
                        elif pv - nv <= veps:
                            np = (cur_p, idx, oname) if is_prom else cur_p
                            if _path_tie_key(np) < _path_tie_key(prev[3]):
                                dest[key] = (nv, nm, nt, np)

        # Clean any empty count buckets (e.g. all transitions exceeded budget)
        nxt_by_cnt = {c: d for c, d in nxt_by_cnt.items() if d}
        if not nxt_by_cnt:
            return {
                "feasible": False,
                "reason": f"Budget infeasible at layer {idx} (check pinned layers vs budget/max_layers)",
                "budget_gib": budget_gib,
                "max_delta_ms": max_delta_ms,
                "max_layers": max_layers,
            }

        pruned_by_cnt: dict[int, dict[tuple[float, float], _DpState]] = {}
        total_states = 0
        for ncnt, dest in nxt_by_cnt.items():
            pruned = _prune_pareto_states(dest, is_1d=is_1d)
            if pruned:
                pruned_by_cnt[ncnt] = pruned
                total_states += len(pruned)
        if total_states > max_dp_states:
            raise EstimatorError(
                "ERR_DP_STATE_LIMIT",
                f"Pareto DP exceeded --max-dp-states={max_dp_states} at layer {idx} "
                f"({total_states} states). Increase --max-dp-states or coarsen cost precision.",
            )
        states_by_cnt = pruned_by_cnt

    all_final_states: list[_DpState] = [
        st for bucket in states_by_cnt.values() for st in bucket.values()
    ]
    max_val = max(st[0] for st in all_final_states)
    tied_best = [st for st in all_final_states if st[0] >= max_val - _val_eps(max_val, st[0])]
    best_val, _, _, best_node = min(
        tied_best,
        key=lambda st: (round(st[1], 12), round(st[2], 12), _path_tie_key(st[3])),
    )
    best_path = _unwind_path(best_node)

    opt_by_layer = {i: {o["name"]: o for o in e["options"]} for i, e in enumerate(norm["layers"])}
    selected_layers = sorted(idx for idx, _ in best_path)
    tier_assignments = {str(idx): tier for idx, tier in best_path}

    chosen_opts = [opt_by_layer[idx][tier] for idx, tier in best_path]
    if all(o["has_explicit_bytes"] for o in chosen_opts):
        exact_gib: float | None = sum(float(o["extra_gib"] or 0.0) for o in chosen_opts)
    else:
        exact_gib = None
    if all(o["has_explicit_ms"] for o in chosen_opts):
        exact_ms: float | None = sum(float(o["extra_ms"] or 0.0) for o in chosen_opts)
    else:
        exact_ms = None

    scores = _score_additive_kl(norm, best_val)
    return {
        "feasible": True,
        "budget_gib": budget_gib,
        "max_delta_ms": max_delta_ms,
        "max_layers": max_layers,
        "k": len(selected_layers),
        "layers": selected_layers,
        "tier_assignments": tier_assignments,
        "mask_ranges": format_layer_mask_ranges(selected_layers),
        "mask_hex": format_layer_mask_hex(selected_layers, norm["num_layers"]),
        "weight_rule": format_weight_rule(
            selected_layers, component=component, form=form, template=rule_template
        ),
        **scores,
        "extra_gib": exact_gib,
        "extra_ms": exact_ms,
        "geometry": classify_mask_shape(
            selected_layers, norm["num_layers"], key_zone=key_zone
        ),
        "pareto_frontier_states": len(all_final_states),
    }


# ---------------------------------------------------------------------------
# K-Sweep Pareto Curve, LOO Probe Emitter, Additivity Verifier & Static Prior
# ---------------------------------------------------------------------------

def sweep_k_frontier(
    norm: dict[str, Any],
    *,
    k_values: list[int] | None = None,
    pin_layers: set[int] | None = None,
    exclude_layers: set[int] | None = None,
    component: str = "moe.*",
    form: str = "native",
    rule_template: str = DEFAULT_RULE_TEMPLATE,
) -> dict[str, Any]:
    """Compute optimal M*(K) curve across eligible K and locate diminishing-returns knee."""
    num_layers = norm["num_layers"]
    pins = {_validate_layer_index(i, num_layers, "pin") for i in (pin_layers or ())}
    excl = {_validate_layer_index(i, num_layers, "exclude") for i in (exclude_layers or ())}
    if pins & excl:
        raise EstimatorError("ERR_INVALID_ARGS", f"Layers both pinned and excluded: {sorted(pins & excl)}")

    unmeasured = {e["layer"] for e in norm["layers"] if not e["measured"] or not e["has_promoted_option"]}
    for idx in sorted(pins):
        if idx in unmeasured:
            raise EstimatorError("ERR_INVALID_ARGS", f"Pinned layer {idx} is unmeasured.")

    effective_excl = excl | unmeasured
    max_k = num_layers - len(effective_excl)
    ks = k_values if k_values is not None else list(range(len(pins), max_k + 1))

    rows: list[dict[str, Any]] = []
    prev_saved = 0.0
    knee_k: int | None = None
    best_knee_score = 0.0
    raw_total_possible = sum(
        e["delta_kl"]
        for e in norm["layers"]
        if e["layer"] not in effective_excl and e["delta_kl"] > 0.0
    )

    for k in ks:
        if k < len(pins) or k > max_k:
            continue
        res = solve_exact_k(
            norm,
            k,
            pin_layers=pins,
            exclude_layers=excl,
            component=component,
            form=form,
            rule_template=rule_template,
        )
        opt = res["optimal"]
        marg = opt["predicted_kl_saved"] - prev_saved if rows else opt["predicted_kl_saved"]
        prev_saved = opt["predicted_kl_saved"]

        if raw_total_possible > 1e-18 and max_k > 0:
            x_norm = k / max_k
            y_norm = opt["predicted_kl_saved"] / raw_total_possible
            knee_dist = y_norm - x_norm
            if knee_dist > best_knee_score + 1e-9:
                best_knee_score = knee_dist
                knee_k = k

        rows.append(
            {
                "k": k,
                "mask_ranges": opt["mask_ranges"],
                "mask_hex": opt["mask_hex"],
                "shape": opt["geometry"]["shape"],
                "key_zone_coverage_pct": opt["geometry"]["key_zone_coverage_pct"],
                "predicted_kl": opt["predicted_kl"],
                "predicted_kl_saved": opt["predicted_kl_saved"],
                "marginal_kl_saved": marg,
                "extra_gib": opt["extra_gib"],
                "extra_ms": opt["extra_ms"],
                "vs_prefix_extra_kl_saved": (
                    res["advantage_vs_prefix"]["extra_kl_saved"]
                    if res["advantage_vs_prefix"]
                    else 0.0
                ),
                "vs_best_bookend_extra_kl_saved": (
                    res["advantage_vs_best_bookend"]["extra_kl_saved"]
                    if res["advantage_vs_best_bookend"]
                    else None
                ),
            }
        )

    return {
        "recommended_knee_k": knee_k,
        "knee_distance_above_uniform": best_knee_score if knee_k is not None else 0.0,
        "points": rows,
    }


def emit_loo_masks(
    num_layers: int,
    *,
    probe_mode: str = "loo_quantize_one_from_teacher",
    component: str = "moe.*",
    quant_form: str = "mxfp8",
    native_form: str = "native",
    rule_template: str = DEFAULT_RULE_TEMPLATE,
    exclude_layers: set[int] | None = None,
    dense_layers: set[int] | None = None,
    include_dense_probes: bool = False,
    catalog_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit the exact O(L) Leave-One-Out probe specs matching the requested probe_mode."""
    _require_positive_int(num_layers, "num_layers")
    if probe_mode not in ("loo_quantize_one_from_teacher", "loo_promote_one_from_all_quant"):
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Unsupported LOO probe_mode {probe_mode!r}; use 'loo_quantize_one_from_teacher' "
            "or 'loo_promote_one_from_all_quant'.",
        )
    excl = {_validate_layer_index(i, num_layers, "exclude") for i in (exclude_layers or ())}
    dense = {_validate_layer_index(i, num_layers, "dense") for i in (dense_layers or ())}

    is_moe_component = component.lower().startswith("moe")
    skipped_dense = sorted(dense - excl) if (is_moe_component and not include_dense_probes) else []
    skip_set = excl | set(skipped_dense)

    all_layers = set(range(num_layers))
    probes: list[dict[str, Any]] = []
    for idx in range(num_layers):
        if idx in skip_set:
            continue
        lkind = "dense_or_non_moe" if idx in dense else "moe_or_layer"
        if probe_mode == "loo_quantize_one_from_teacher":
            high_prec = sorted(all_layers - {idx})
            probes.append(
                {
                    "target_layer": idx,
                    "quantized_layer": idx,
                    "layer_kind": lkind,
                    "hybridafd_local_layer_mask_ranges": format_layer_mask_ranges(high_prec),
                    "hybridafd_local_layer_mask_hex": format_layer_mask_hex(high_prec, num_layers),
                    "quantize_only_rule": format_weight_rule(
                        [idx], component=component, form=quant_form, template=rule_template
                    ),
                    "keep_others_rule": format_weight_rule(
                        high_prec, component=component, form=native_form, template=rule_template
                    ),
                }
            )
        else:
            high_prec = [idx]
            others = sorted(all_layers - {idx})
            probes.append(
                {
                    "target_layer": idx,
                    "promoted_layer": idx,
                    "layer_kind": lkind,
                    "hybridafd_local_layer_mask_ranges": format_layer_mask_ranges(high_prec),
                    "hybridafd_local_layer_mask_hex": format_layer_mask_hex(high_prec, num_layers),
                    "promote_only_rule": format_weight_rule(
                        high_prec, component=component, form=native_form, template=rule_template
                    ),
                    "quantize_others_rule": format_weight_rule(
                        others, component=component, form=quant_form, template=rule_template
                    ),
                }
            )

    warnings: list[str] = []
    supports_mask: bool | None = None
    if catalog_model is not None:
        supports_mask = bool(catalog_model["supports_local_layer_mask"])
        if not supports_mask:
            warnings.append(
                f"Catalog model {catalog_model['slug']!r} does not declare supports_local_layer_mask=true; "
                "HybridAFD --local-layer-mask values are informational only (not accepted by ./hybridafd serve)."
            )
    if skipped_dense:
        warnings.append(
            f"Skipped {len(skipped_dense)} non-MoE/dense layers ({format_layer_mask_ranges(skipped_dense)}) "
            f"for component={component!r}. Pass --include-dense-probes or a non-MoE component to probe them."
        )
    if probe_mode == "loo_quantize_one_from_teacher":
        warnings.append(
            "Teacher-anchored LOO probes keep L-1 layers in teacher precision per probe (intended for "
            "offline per-layer quantization/repacking or unified-memory hosts, not small-VRAM single-GPU placement)."
        )

    return {
        "schema": SCHEMA_VERSION,
        "mode": "loo_probe_plan",
        "probe_mode": probe_mode,
        "num_layers": num_layers,
        "probe_count": len(probes),
        "excluded_layers": sorted(excl),
        "skipped_dense_layers": skipped_dense,
        "hybridafd_local_layer_mask_supported": supports_mask,
        "catalog_model": catalog_model,
        "warnings": warnings,
        "probes": probes,
    }


def verify_mask_additivity(
    norm: dict[str, Any],
    measured_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare additive LOO predictions against actual measured end-to-end multi-layer mask KL."""
    if not isinstance(measured_records, list):
        raise EstimatorError("ERR_INVALID_ARGS", "Measured mask records must be a JSON list")
    num_layers = norm["num_layers"]
    rows: list[dict[str, Any]] = []
    abs_errs: list[float] = []
    signed_resids: list[float] = []

    for rec in measured_records:
        if not isinstance(rec, dict):
            raise EstimatorError("ERR_INVALID_ARGS", f"Invalid measured record: {rec!r}")
        name = str(rec.get("name") or rec.get("mask") or "unnamed")
        if "layers" in rec:
            raw_l = rec["layers"]
            if not isinstance(raw_l, list):
                raise EstimatorError("ERR_INVALID_ARGS", f"Record {name!r} 'layers' must be a list")
            seen_l: set[int] = set()
            sel: list[int] = []
            for x in raw_l:
                idx = _validate_layer_index(x, num_layers, f"record[{name!r}].layers")
                if idx in seen_l:
                    raise EstimatorError(
                        "ERR_INVALID_ARGS", f"Duplicate layer index {idx} in measured record {name!r}"
                    )
                seen_l.add(idx)
                sel.append(idx)
            sel.sort()
        elif "mask" in rec:
            try:
                sel = sorted(parse_layer_mask_spec(str(rec["mask"]), num_layers))
            except ValueError as exc:
                raise EstimatorError("ERR_INVALID_ARGS", str(exc)) from exc
        else:
            raise EstimatorError("ERR_INVALID_ARGS", f"Measured record missing 'mask' or 'layers': {rec!r}")

        if "measured_kl" not in rec:
            raise EstimatorError("ERR_INVALID_ARGS", f"Measured record {name!r} missing 'measured_kl'")
        meas_kl = _as_float(rec["measured_kl"], f"record[{name!r}].measured_kl")
        if meas_kl < 0.0:
            raise EstimatorError(
                "ERR_INVALID_ARGS",
                f"Negative measured_kl in record {name!r}: {meas_kl}",
            )

        ev = evaluate_binary_mask(norm, sel, name=name)
        pred_kl = ev["predicted_kl"]
        resid = meas_kl - pred_kl
        eps = _val_eps(meas_kl, pred_kl)
        if meas_kl <= 1e-18:
            if abs(resid) <= 1e-12:
                rel_err_pct: float | None = 0.0
                regime = "additive"
            else:
                rel_err_pct = None
                regime = "non_zero_prediction_at_zero_measured"
        else:
            rel_err_pct = 100.0 * abs(resid) / meas_kl
            if rel_err_pct <= 10.0 or abs(resid) <= eps:
                regime = "additive"
            elif resid > 0.0:
                regime = "super_additive_compounding"
            else:
                regime = "sub_additive_overlap"

        abs_errs.append(abs(resid))
        signed_resids.append(resid)
        rows.append(
            {
                "name": name,
                "k": len(sel),
                "layers": sel,
                "mask_ranges": ev["mask_ranges"],
                "predicted_kl": pred_kl,
                "predicted_kl_unclamped": ev["predicted_kl_unclamped"],
                "measured_kl": meas_kl,
                "interaction_residual": resid,
                "abs_error_pct": rel_err_pct,
                "regime": regime,
            }
        )

    # Tie-safe pairwise rank concordance + Kendall tau_b (one-sided ties are NOT discordant)
    concordant = 0
    discordant = 0
    tied_pred_only = 0
    tied_meas_only = 0
    tied_both = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            pi, pj = rows[i]["predicted_kl"], rows[j]["predicted_kl"]
            mi, mj = rows[i]["measured_kl"], rows[j]["measured_kl"]
            dp = pi - pj
            dm = mi - mj
            tie_p = abs(dp) <= _val_eps(pi, pj)
            tie_m = abs(dm) <= _val_eps(mi, mj)
            if tie_p and tie_m:
                tied_both += 1
            elif tie_p:
                tied_pred_only += 1
            elif tie_m:
                tied_meas_only += 1
            elif dp * dm > 0.0:
                concordant += 1
            else:
                discordant += 1

    strict_pairs = concordant + discordant
    rank_concordance = (concordant / strict_pairs) if strict_pairs > 0 else None
    denom_p = concordant + discordant + tied_pred_only
    denom_m = concordant + discordant + tied_meas_only
    kendall_tau_b = (
        (concordant - discordant) / math.sqrt(denom_p * denom_m)
        if denom_p > 0 and denom_m > 0
        else None
    )

    return {
        "schema": SCHEMA_VERSION,
        "mode": "additivity_verification",
        "anchor_mode": norm["anchor_mode"],
        "count": len(rows),
        "mae_kl": (sum(abs_errs) / len(abs_errs)) if abs_errs else None,
        "mean_signed_residual": (sum(signed_resids) / len(signed_resids)) if signed_resids else None,
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
        "tied_pairs": {
            "pred_only": tied_pred_only,
            "meas_only": tied_meas_only,
            "both": tied_both,
        },
        "pairwise_rank_concordance": rank_concordance,
        "kendall_tau_b": kendall_tau_b,
        "masks": rows,
    }


def generate_static_prior_candidates(
    num_layers: int,
    k: int,
    *,
    dense_layers: set[int] | None = None,
    full_attn_layers: set[int] | None = None,
    pin_layers: set[int] | None = None,
    exclude_layers: set[int] | None = None,
    component: str = "moe.*",
    form: str = "native",
    rule_template: str = DEFAULT_RULE_TEMPLATE,
    key_zone: tuple[float, float] = DEFAULT_KEY_ZONE,
    catalog_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate explicitly-labeled unmeasured candidate masks for a fast A/B sweep."""
    _require_positive_int(num_layers, "num_layers")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k > num_layers:
        raise EstimatorError("ERR_INVALID_ARGS", f"K={k} out of range [1, {num_layers}]")

    dense = {_validate_layer_index(i, num_layers, "dense") for i in (dense_layers or ())}
    attn = {_validate_layer_index(i, num_layers, "full_attn") for i in (full_attn_layers or ())}
    pins = {_validate_layer_index(i, num_layers, "pin") for i in (pin_layers or ())}
    excl = {_validate_layer_index(i, num_layers, "exclude") for i in (exclude_layers or ())}

    if pins & excl:
        raise EstimatorError("ERR_INVALID_ARGS", f"Layers both pinned and excluded: {sorted(pins & excl)}")
    if dense & excl:
        raise EstimatorError("ERR_INVALID_ARGS", f"Dense layers conflict with excluded layers: {sorted(dense & excl)}")
    if len(dense) > k:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Dense layer count ({len(dense)}) exceeds K={k}; increase --k or reduce --dense-layers.",
        )
    effective_pins = pins | dense
    if len(effective_pins) > k:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Combined pinned + dense layer count ({len(effective_pins)}) exceeds K={k}.",
        )
    avail = [i for i in range(num_layers) if i not in excl]
    if len(avail) < k:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Only {len(avail)} layers available after exclusions; cannot build K={k} candidates.",
        )

    avail_rem = [i for i in avail if i not in effective_pins]
    need = k - len(effective_pins)
    kz = plato_key_zone_indices(num_layers, key_zone)
    candidates: dict[str, list[int]] = {}

    prefix_layers = sorted(effective_pins | set(avail_rem[:need]))
    prefix_name = "prefix" if prefix_layers == list(range(k)) else "prefix_constrained"
    candidates[prefix_name] = prefix_layers

    for tail in (2, 3):
        if tail <= need < len(avail_rem):
            layers = sorted(effective_pins | set(avail_rem[:need - tail]) | set(avail_rem[-tail:]))
            # At small K the tail may consume the entire budget, leaving no leading bookend.
            label = "bookend_tail" if layers[0] < avail_rem[-tail] else "tail"
            candidates[f"{label}{tail}"] = layers

    candidates[_key_zone_label(key_zone)] = build_platos_key_mask(
        num_layers,
        k,
        pin_layers=effective_pins,
        exclude_layers=excl,
        include_entry_layers=not bool(dense),
        key_zone=key_zone,
    )

    if attn:
        kz_set = set(kz)
        center = 0.5 * (kz[0] + kz[-1]) if kz else 0.30 * num_layers
        avail_set = set(avail)
        sel: list[int] = []
        seen: set[int] = set()
        order = (
            sorted(effective_pins)
            + sorted((attn & kz_set) & avail_set)
            + sorted((attn - kz_set) & avail_set, key=lambda i: (abs(i - center), i))
            + sorted((kz_set - attn) & avail_set, key=lambda i: (abs(i - center), i))
            + sorted(avail_set - effective_pins - kz_set - attn, key=lambda i: (abs(i - center), i))
        )
        for idx in order:
            if len(sel) >= k:
                break
            if idx not in seen:
                seen.add(idx)
                sel.append(idx)
        candidates["attn_plus_key_zone"] = sorted(sel)

    out_rows = []
    seen_masks: dict[tuple[int, ...], str] = {}
    deduped_aliases: dict[str, str] = {}
    for cname, clayers in candidates.items():
        key = tuple(clayers)
        if key in seen_masks:
            deduped_aliases[cname] = seen_masks[key]
            continue
        seen_masks[key] = cname
        out_rows.append(
            {
                "name": cname,
                "k": len(clayers),
                "layers": clayers,
                "mask_ranges": format_layer_mask_ranges(clayers),
                "mask_hex": format_layer_mask_hex(clayers, num_layers),
                "weight_rule": format_weight_rule(
                    clayers, component=component, form=form, template=rule_template
                ),
                "geometry": classify_mask_shape(clayers, num_layers, key_zone=key_zone),
            }
        )

    warnings: list[str] = []
    if catalog_model is not None and not catalog_model["supports_local_layer_mask"]:
        warnings.append(
            f"Catalog model {catalog_model['slug']!r} does not declare supports_local_layer_mask=true; "
            "use emitted masks for offline mixed-precision quantization or dual-quant experiments."
        )

    return {
        "schema": SCHEMA_VERSION,
        "provenance": "heuristic_prior_unmeasured",
        "warning": (
            "Static architectural candidates only (not measured KL). Run an O(L) LOO KL "
            "sensitivity sweep and re-run with --sensitivity <path> to compute the data-driven optimum."
        ),
        "warnings": warnings,
        "num_layers": num_layers,
        "k": k,
        "platos_key_band": format_layer_mask_ranges(kz),
        "catalog_model": catalog_model,
        "deduped_aliases": deduped_aliases,
        "candidates": out_rows,
    }


# ---------------------------------------------------------------------------
# CLI & Markdown rendering
# ---------------------------------------------------------------------------

def _render_markdown_summary(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    for w in payload.get("warnings") or []:
        lines.append(f"> Warning: {w}")
    if lines:
        lines.append("")

    mode = payload.get("mode")
    if mode == "loo_probe_plan":
        lines.append(
            f"# LOO Sensitivity Probe Plan ({payload['probe_count']}/{payload['num_layers']} layers, "
            f"mode={payload['probe_mode']})"
        )
        lines.append("| Layer | Kind | HybridAFD `--local-layer-mask` | Hex | Rule |")
        lines.append("|---:|---|---|---|---|")
        for p in payload["probes"]:
            rule = p.get("quantize_only_rule") or p.get("promote_only_rule")
            lines.append(
                f"| `{p['target_layer']}` | `{p['layer_kind']}` "
                f"| `{p['hybridafd_local_layer_mask_ranges']}` "
                f"| `{p['hybridafd_local_layer_mask_hex']}` | `{rule}` |"
            )
        return "\n".join(lines)

    if payload.get("provenance") == "heuristic_prior_unmeasured":
        lines.append(
            f"# Static Sandwich Prior Candidates (L={payload['num_layers']}, K={payload['k']}, "
            f"key-zone band={payload['platos_key_band']})"
        )
        lines.append(f"> {payload['warning']}\n")
        lines.append("| Candidate | Shape | Key-Zone Cov | Ranges | Hex | Weight Rule |")
        lines.append("|---|---|---:|---|---|---|")
        for c in payload["candidates"]:
            lines.append(
                f"| `{c['name']}` | `{c['geometry']['shape']}` | `{c['geometry']['key_zone_coverage_pct']}%` "
                f"| `{c['mask_ranges']}` | `{c['mask_hex']}` | `{c['weight_rule']}` |"
            )
        return "\n".join(lines)

    if "exact_k" in payload and payload["exact_k"] is not None:
        ek = payload["exact_k"]
        lines.append(
            f"# Optimal Sandwich Estimate — {payload['model']} "
            f"(L={payload['num_layers']}, K={ek['k']}, anchor={payload['anchor_mode']})"
        )
        lines.append("| Strategy | Shape | Key-Zone Cov | Ranges | Pred KL | KL Saved | Extra GiB |")
        lines.append("|---|---|---:|---|---:|---:|---:|")
        all_rows = [ek["optimal"]] + [
            v
            for v in (
                ek["baselines"]["prefix"],
                ek["baselines"]["best_bookend"],
                ek["baselines"]["platos_key"],
            )
            if v is not None
        ]
        for r in all_rows:
            gib_s = f"{r['extra_gib']:.2f}" if r["extra_gib"] is not None else "n/a"
            lines.append(
                f"| `{r['name']}` | `{r['geometry']['shape']}` | `{r['geometry']['key_zone_coverage_pct']}%` "
                f"| `{r['mask_ranges']}` | `{_fmt_kl(r['predicted_kl'])}` "
                f"| `{_fmt_kl(r['predicted_kl_saved'])}` | `{gib_s}` |"
            )
    if "budget_knapsack" in payload and payload["budget_knapsack"] is not None:
        bk = payload["budget_knapsack"]
        lines.append("\n## Budget Sandwich Result")
        if not bk.get("feasible"):
            lines.append(f"- **Infeasible:** {bk.get('reason')}")
        else:
            gib_s = f"{bk['extra_gib']:.4f} GiB" if bk["extra_gib"] is not None else "n/a GiB"
            ms_s = f"{bk['extra_ms']:.4f} ms" if bk["extra_ms"] is not None else "n/a ms"
            pct_s = (
                f"{bk['pct_of_baseline_kl_saved']:.2f}%"
                if bk["pct_of_baseline_kl_saved"] is not None
                else "clamped/n/a"
            )
            lines.append(
                f"- **Mask:** `{bk['mask_ranges']}` (`{bk['mask_hex']}`, shape=`{bk['geometry']['shape']}`, "
                f"K={bk['k']}, extra={gib_s} / {ms_s})"
            )
            lines.append(
                f"- **Predicted KL:** `{_fmt_kl(bk['predicted_kl'])}` "
                f"(saved `{_fmt_kl(bk['predicted_kl_saved'])}`, `{pct_s}` of anchor KL)"
            )
            if bk.get("weight_rule"):
                lines.append(f"- **Weight rule:** `--weight-rule {bk['weight_rule']}`")
    if "frontier" in payload and payload["frontier"] is not None:
        fr = payload["frontier"]
        lines.append(
            f"\n## K-Sweep Frontier (Recommended knee: K={fr['recommended_knee_k']}, "
            f"distance={fr['knee_distance_above_uniform']:.4f})"
        )
        lines.append("| K | Shape | Ranges | Pred KL | Marginal ΔKL | vs Prefix ΔKL |")
        lines.append("|---:|---|---|---:|---:|---:|")
        for pt in fr["points"]:
            lines.append(
                f"| `{pt['k']}` | `{pt['shape']}` | `{pt['mask_ranges']}` "
                f"| `{_fmt_kl(pt['predicted_kl'])}` | `{_fmt_kl(pt['marginal_kl_saved'])}` "
                f"| `{_fmt_kl_signed(pt['vs_prefix_extra_kl_saved'])}` |"
            )
    if "verification" in payload and payload["verification"] is not None:
        vr = payload["verification"]
        conc_s = (
            f"{vr['pairwise_rank_concordance']:.4f}"
            if vr["pairwise_rank_concordance"] is not None
            else "n/a"
        )
        lines.append(
            f"\n## Additivity Verification (MAE={_fmt_kl(vr['mae_kl'])}, rank concordance={conc_s})"
        )
        lines.append("| Mask | Pred KL | Measured KL | Residual | Abs Err % | Regime |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for m in vr["masks"]:
            err_s = f"{m['abs_error_pct']:.1f}%" if m["abs_error_pct"] is not None else "n/a"
            lines.append(
                f"| `{m['name']}` (`{m['mask_ranges']}`) | `{_fmt_kl(m['predicted_kl'])}` "
                f"| `{_fmt_kl(m['measured_kl'])}` | `{_fmt_kl_signed(m['interaction_residual'])}` "
                f"| `{err_s}` | `{m['regime']}` |"
            )
    hg = payload.get("headroom_gate")
    if isinstance(hg, dict) and hg.get("recommended_action") == "skip_low_headroom":
        lines.append(f"\n> **Stage 1 KL Go/No-Go Warning (`skip_low_headroom`):** {hg.get('reason')}")
    return "\n".join(lines)


LOW_HEADROOM_BASELINE_KL = 0.010
MIN_MEANINGFUL_KL_GAIN = 0.002


def evaluate_headroom_gate(
    norm: dict[str, Any],
    *,
    exact_k: dict[str, Any] | None = None,
    budget_knapsack: dict[str, Any] | None = None,
    frontier: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flag mixed-precision candidates whose absolute KL headroom is too small to justify sandwich overhead."""
    baseline_kl = norm.get("measured_all_quant_kl")
    if baseline_kl is None:
        baseline_kl = norm.get("anchor_kl")
    pred_saved: float | None = None
    if isinstance(budget_knapsack, dict) and budget_knapsack.get("feasible"):
        pred_saved = budget_knapsack.get("predicted_kl_saved")
    elif isinstance(exact_k, dict) and isinstance(exact_k.get("optimal"), dict):
        pred_saved = exact_k["optimal"].get("predicted_kl_saved")
    elif isinstance(frontier, dict):
        knee_k = frontier.get("recommended_knee_k")
        for pt in frontier.get("points") or []:
            if pt.get("k") == knee_k:
                pred_saved = pt.get("predicted_kl_saved")
                break
        if pred_saved is None and frontier.get("points"):
            pred_saved = max(
                (pt.get("predicted_kl_saved") or 0.0 for pt in frontier["points"]),
                default=None,
            )
    if pred_saved is None:
        pred_saved = norm.get("sum_loo_delta_kl")

    reasons: list[str] = []
    if baseline_kl is not None and float(baseline_kl) < LOW_HEADROOM_BASELINE_KL:
        reasons.append(
            f"uniform quantized baseline KL {float(baseline_kl):.6f} nats is already below "
            f"{LOW_HEADROOM_BASELINE_KL:.3f} nats"
        )
    if pred_saved is not None and float(pred_saved) < MIN_MEANINGFUL_KL_GAIN:
        reasons.append(
            f"predicted absolute KL reduction {float(pred_saved):.6f} nats is below "
            f"{MIN_MEANINGFUL_KL_GAIN:.3f} nats"
        )
    skip = bool(reasons)
    return {
        "recommended_action": "skip_low_headroom" if skip else "proceed",
        "baseline_kl": float(baseline_kl) if baseline_kl is not None else None,
        "predicted_kl_saved": float(pred_saved) if pred_saved is not None else None,
        "baseline_threshold_kl": LOW_HEADROOM_BASELINE_KL,
        "min_gain_threshold_kl": MIN_MEANINGFUL_KL_GAIN,
        "reason": (
            "; ".join(reasons)
            + " — keep uniform quantization unless a specific domain shows a real failure."
            if skip
            else "Sufficient absolute KL headroom to justify evaluating mixed-precision sandwiches."
        ),
    }


class _TypedArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass that raises EstimatorError for uniform JSON error output."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise EstimatorError("ERR_INVALID_ARGS", message, exit_code=2)


def build_parser() -> argparse.ArgumentParser:
    p = _TypedArgumentParser(
        description="Estimate optimal mixed-precision sandwich layer masks from LOO KL sensitivity."
    )
    p.add_argument("--sensitivity", type=Path, help="Path to per-layer LOO sensitivity JSON.")
    p.add_argument("--model", type=str, help="Optional catalog slug from models/catalog.json.")
    p.add_argument("--num-layers", type=int, help="Backbone layer count (when no --sensitivity/--model).")
    p.add_argument(
        "--k",
        type=int,
        help="Target high-precision layer count K (also acts as max_layers cap when combined with budget knapsack).",
    )
    p.add_argument("--budget-gib", type=float, help="Max extra VRAM budget in GiB for knapsack solver.")
    p.add_argument("--max-delta-ms", type=float, help="Max extra step latency budget in ms.")
    p.add_argument(
        "--max-dp-states",
        type=int,
        default=DEFAULT_MAX_DP_STATES,
        help=f"Hard cap on Pareto DP frontier states (1D and 2D; default: {DEFAULT_MAX_DP_STATES}).",
    )
    p.add_argument("--pin-layers", type=str, default="", help="Layer mask always promoted (e.g. '0-2').")
    p.add_argument("--exclude-layers", type=str, default="", help="Layer mask never promoted.")
    p.add_argument("--sweep-k", action="store_true", help="Emit full K Pareto frontier & knee.")
    p.add_argument("--verify-masks", type=Path, help="JSON file with measured multi-layer masks to check additivity.")
    p.add_argument("--emit-loo-masks", action="store_true", help="Emit the L leave-one-out probe masks.")
    p.add_argument(
        "--probe-mode",
        type=str,
        default="loo_quantize_one_from_teacher",
        choices=("loo_quantize_one_from_teacher", "loo_promote_one_from_all_quant"),
        help="Probe direction for --emit-loo-masks.",
    )
    p.add_argument(
        "--include-dense-probes",
        action="store_true",
        help="Include dense/non-MoE catalog layers in --emit-loo-masks even for moe.* component.",
    )
    p.add_argument("--static-prior", action="store_true", help="Emit explicitly-labeled unmeasured candidate masks.")
    p.add_argument("--dense-layers", type=str, default="", help="Dense/entry layers for --static-prior / --emit-loo-masks.")
    p.add_argument("--full-attn-layers", type=str, default="", help="Full-attention layer indices for --static-prior.")
    p.add_argument("--rule-component", type=str, default="moe.*", help="Component selector for weight rules.")
    p.add_argument("--rule-form", type=str, default="native", help="Promoted form for weight rules.")
    p.add_argument("--rule-quant-form", type=str, default="mxfp8", help="Quantized form for LOO weight rules.")
    p.add_argument(
        "--rule-template",
        type=str,
        default=DEFAULT_RULE_TEMPLATE,
        help=f"Format template for external weight rules (default: {DEFAULT_RULE_TEMPLATE!r}).",
    )
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return p


def _emit_error(code: str, message: str, *, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                {
                    "ok": False,
                    "schema": SCHEMA_VERSION,
                    "code": code,
                    "message": message,
                },
                indent=2,
            )
        )
    else:
        print(f"error[{code}]: {message}", file=sys.stderr)


def _run_cli(args: argparse.Namespace) -> int:
    # Validate --rule-template eagerly for all modes (even when K=0 or 0 probes).
    format_weight_rule(
        [0],
        component=args.rule_component,
        form=args.rule_form,
        template=args.rule_template,
    )
    catalog_entry: dict[str, Any] | None = None
    catalog_meta: dict[str, Any] | None = None
    if args.model:
        catalog_entry = lookup_catalog_model(args.model)
        catalog_meta = catalog_model_summary(catalog_entry)

    num_layers = args.num_layers
    if num_layers is not None:
        _require_positive_int(num_layers, "--num-layers")
    if catalog_meta is not None:
        cat_L = catalog_meta["num_layers"]
        if num_layers is not None and num_layers != cat_L:
            raise EstimatorError(
                "ERR_INVALID_ARGS",
                f"--num-layers ({num_layers}) disagrees with catalog model {args.model!r} ({cat_L} backbone layers).",
            )
        num_layers = cat_L

    if args.emit_loo_masks:
        if num_layers is None:
            raise EstimatorError("ERR_INVALID_ARGS", "--emit-loo-masks requires --num-layers or --model")
        excl = parse_layer_mask_spec(args.exclude_layers, num_layers) if args.exclude_layers else set()
        dense = parse_layer_mask_spec(args.dense_layers, num_layers) if args.dense_layers else set()
        if not dense and catalog_meta is not None:
            dense = set(catalog_meta["non_moe_layers"])
        out = emit_loo_masks(
            num_layers,
            probe_mode=args.probe_mode,
            component=args.rule_component,
            quant_form=args.rule_quant_form,
            native_form=args.rule_form,
            rule_template=args.rule_template,
            exclude_layers=excl,
            dense_layers=dense,
            include_dense_probes=args.include_dense_probes,
            catalog_model=catalog_meta,
        )
        print(json.dumps(out, indent=2) if args.json else _render_markdown_summary(out))
        return 0

    if args.static_prior:
        if num_layers is None or args.k is None:
            raise EstimatorError("ERR_INVALID_ARGS", "--static-prior requires --num-layers (or --model) and --k")
        dense = parse_layer_mask_spec(args.dense_layers, num_layers) if args.dense_layers else set()
        extra_warnings: list[str] = []
        if not dense and catalog_meta is not None and catalog_meta["dense_layers"]:
            cat_dense = catalog_meta["dense_layers"]
            if len(cat_dense) <= args.k:
                dense = set(cat_dense)
            else:
                extra_warnings.append(
                    f"Catalog leading dense layers ({format_layer_mask_ranges(cat_dense)}, count={len(cat_dense)}) "
                    f"exceed K={args.k} and were not auto-pinned; pass --dense-layers explicitly to override."
                )
        attn = parse_layer_mask_spec(args.full_attn_layers, num_layers) if args.full_attn_layers else set()
        pins = parse_layer_mask_spec(args.pin_layers, num_layers) if args.pin_layers else set()
        excl = parse_layer_mask_spec(args.exclude_layers, num_layers) if args.exclude_layers else set()
        out = generate_static_prior_candidates(
            num_layers,
            args.k,
            dense_layers=dense,
            full_attn_layers=attn,
            pin_layers=pins,
            exclude_layers=excl,
            component=args.rule_component,
            form=args.rule_form,
            rule_template=args.rule_template,
            catalog_model=catalog_meta,
        )
        if extra_warnings:
            out["warnings"] = extra_warnings + list(out.get("warnings") or [])
        print(json.dumps(out, indent=2) if args.json else _render_markdown_summary(out))
        return 0

    if not args.sensitivity:
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            "Provide --sensitivity <path>, --emit-loo-masks, or --static-prior",
        )

    if not args.sensitivity.exists():
        raise EstimatorError("ERR_CONFIG_NOT_FOUND", f"Sensitivity file not found: {args.sensitivity}")
    if not args.sensitivity.is_file():
        raise EstimatorError("ERR_INVALID_ARGS", f"Sensitivity path is not a regular file: {args.sensitivity}")
    raw = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    norm = normalize_sensitivity_data(raw)
    L = norm["num_layers"]

    if num_layers is not None and L != num_layers:
        src = f"catalog model {args.model!r}" if catalog_meta is not None else "--num-layers"
        raise EstimatorError(
            "ERR_INVALID_ARGS",
            f"Sensitivity file has num_layers={L}, which does not match {src} ({num_layers} backbone layers).",
        )

    warnings = list(norm["warnings"])
    if catalog_meta is not None and not catalog_meta["supports_local_layer_mask"]:
        warnings.append(
            f"Catalog model {catalog_meta['slug']!r} does not declare supports_local_layer_mask=true; "
            "HybridAFD --local-layer-mask values are not accepted by ./hybridafd serve for this slug."
        )

    pins = parse_layer_mask_spec(args.pin_layers, L) if args.pin_layers else set()
    excl = parse_layer_mask_spec(args.exclude_layers, L) if args.exclude_layers else set()

    payload: dict[str, Any] = {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "provenance": norm["probe_mode"],
        "anchor_mode": norm["anchor_mode"],
        "model": catalog_meta["slug"] if catalog_meta is not None else norm["model"],
        "catalog_model": catalog_meta,
        "num_layers": L,
        "measured_layer_count": norm["measured_layer_count"],
        "anchor_kl": norm["anchor_kl"],
        "sum_loo_delta_kl": norm["sum_loo_delta_kl"],
        "measured_all_quant_kl": norm["measured_all_quant_kl"],
        "baseline_all_quant_kl": norm["baseline_all_quant_kl"],
        "global_additivity_gap": norm["global_additivity_gap"],
        "global_additivity_ratio": norm["global_additivity_ratio"],
        "warnings": warnings,
        "exact_k": None,
        "budget_knapsack": None,
        "frontier": None,
        "verification": None,
    }

    if args.k is not None:
        payload["exact_k"] = solve_exact_k(
            norm,
            args.k,
            pin_layers=pins,
            exclude_layers=excl,
            component=args.rule_component,
            form=args.rule_form,
            rule_template=args.rule_template,
        )

    exit_code = 0
    if args.budget_gib is not None or args.max_delta_ms is not None:
        bk = solve_budget_knapsack(
            norm,
            budget_gib=args.budget_gib,
            max_delta_ms=args.max_delta_ms,
            max_layers=args.k,
            pin_layers=pins,
            exclude_layers=excl,
            max_dp_states=args.max_dp_states,
            component=args.rule_component,
            form=args.rule_form,
            rule_template=args.rule_template,
        )
        payload["budget_knapsack"] = bk
        if not bk.get("feasible", False):
            payload["ok"] = False
            exit_code = 1

    if args.sweep_k or (
        args.k is None
        and args.budget_gib is None
        and args.max_delta_ms is None
        and not args.verify_masks
    ):
        payload["frontier"] = sweep_k_frontier(
            norm,
            pin_layers=pins,
            exclude_layers=excl,
            component=args.rule_component,
            form=args.rule_form,
            rule_template=args.rule_template,
        )

    if args.verify_masks:
        if not args.verify_masks.exists():
            raise EstimatorError("ERR_CONFIG_NOT_FOUND", f"Verify-masks file not found: {args.verify_masks}")
        if not args.verify_masks.is_file():
            raise EstimatorError("ERR_INVALID_ARGS", f"Verify-masks path is not a regular file: {args.verify_masks}")
        meas_raw = json.loads(args.verify_masks.read_text(encoding="utf-8"))
        recs = meas_raw["masks"] if isinstance(meas_raw, dict) and "masks" in meas_raw else meas_raw
        payload["verification"] = verify_mask_additivity(norm, recs)

    payload["headroom_gate"] = evaluate_headroom_gate(
        norm,
        exact_k=payload["exact_k"],
        budget_knapsack=payload["budget_knapsack"],
        frontier=payload["frontier"],
    )
    if payload["headroom_gate"]["recommended_action"] == "skip_low_headroom":
        warnings.append(f"LOW KL HEADROOM ({payload['headroom_gate']['reason']})")

    print(json.dumps(payload, indent=2) if args.json else _render_markdown_summary(payload))
    return exit_code


def main(argv: list[str] | None = None) -> int:
    as_json = "--json" in (sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(argv)
        as_json = bool(args.json)
        return _run_cli(args)
    except EstimatorError as exc:
        _emit_error(exc.code, str(exc), as_json=as_json)
        return exc.exit_code
    except (ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
        _emit_error("ERR_INVALID_ARGS", str(exc), as_json=as_json)
        return 2
    except FileNotFoundError as exc:
        _emit_error("ERR_CONFIG_NOT_FOUND", str(exc), as_json=as_json)
        return 2
    except OSError as exc:
        _emit_error("ERR_INVALID_ARGS", str(exc), as_json=as_json)
        return 2


if __name__ == "__main__":
    sys.exit(main())
