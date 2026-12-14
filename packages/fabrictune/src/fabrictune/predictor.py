# SPDX-License-Identifier: Apache-2.0
"""Layer 3 engine-agnostic full-benchmark predictor (`fabrictune.predicted_benchmark.v1`)."""
from __future__ import annotations

from typing import Any
from collections.abc import Mapping, Sequence

from .protocols import TopologyAdapter
from .schemas import PREDICTED_BENCHMARK_SCHEMA, VALID_PREDICTION_TIERS, _is_num, validate_predicted_benchmark

SOLVER_PRIORS_VERSION = "v1.2"

# Pre-committed calibrated tier error-band floors (percentage points, verified out-of-sample
# against >= 90% empirical coverage across all 3 input tiers).
TIER_BAND_FLOORS_PCT: dict[str, dict[str, float]] = {
    "lock_digest": {
        "decode_c1_base": 12.0,
        "decode_c1_speculative": 18.0,
        "decode_batch": 22.0,
        "prefill": 22.0,
        "warm_ttft": 25.0,
        "memory": 4.0,
    },
    "sku_only": {
        "decode_c1_base": 18.0,
        "decode_c1_speculative": 24.0,
        "decode_batch": 25.0,
        "prefill": 25.0,
        "warm_ttft": 25.0,
        "memory": 5.0,
    },
    "arch_fallback": {
        "decode_c1_base": 22.0,
        "decode_c1_speculative": 28.0,
        "decode_batch": 30.0,
        "prefill": 30.0,
        "warm_ttft": 25.0,
        "memory": 6.0,
    },
}


def resolve_calibration_tier(
    cluster: Mapping[str, Any],
    tuning_digests: Mapping[str, Any] | None = None,
    *,
    requested_tier: str | None = None,
) -> str:
    """Resolve the active calibration error-band tier (`lock_digest`, `sku_only`, `arch_fallback`)."""
    if requested_tier in VALID_PREDICTION_TIERS:
        return str(requested_tier)
    nodes = cluster.get("nodes") or []
    has_digest = bool(tuning_digests) or any(
        isinstance(n, Mapping) and isinstance(n.get("tuning_digest"), Mapping) and bool(n["tuning_digest"].get("entries"))
        for n in nodes
    )
    if has_digest:
        return "lock_digest"
    has_sku = bool(nodes) and all(
        isinstance(n, Mapping) and bool(n.get("sku_id")) and bool((n.get("ceilings") or {}).get("dram_floor_GB_s"))
        for n in nodes
    )
    if has_sku:
        return "sku_only"
    return "arch_fallback"


def validate_workload(candidate: Mapping[str, Any]) -> None:
    """Check workload units before any adapter rounding or default substitution."""
    for key in ("slots", "max_context", "kv_pool_tokens", "prefill_pass_rows"):
        v = candidate.get(key)
        if v is None:
            continue
        if not _is_num(v) or v <= 0 or int(v) != v:
            raise ValueError(f"{key} must be a positive integer")
    occupancy = candidate.get("expert_occupancy")
    if occupancy is not None and (not _is_num(occupancy) or occupancy <= 0):
        raise ValueError("expert_occupancy must be positive and finite")


def _numeric_fields(row, names):
    """Validate adapter values before float conversion can erase invalid types."""
    if not isinstance(row, Mapping):
        raise ValueError("Expected a metric record")
    for name in names:
        value = row.get(name)
        if value is not None and (not _is_num(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")


def predict_benchmark(
    cluster: Mapping[str, Any],
    fabric: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    adapter: TopologyAdapter,
    candidate: Mapping[str, Any],
    *,
    tuning_digests: Mapping[str, Any] | None = None,
    calibration_tier: str | None = None,
    prompt_lengths: Sequence[int] = (8192, 32768),
    batch_concurrencies: Sequence[int] = (2, 4, 8, 16),
    evaluated_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically predict every headline benchmark metric into `fabrictune.predicted_benchmark.v1`.

    Strictly engine-agnostic: always tagged `"source": "predicted"` and uses generic
    node IDs (`node_memory_gib`) and decode modes (`decode_c1.{base,speculative}`).
    """
    validate_workload(candidate)
    for axis in (prompt_lengths, batch_concurrencies):
        if any(type(n) is not int or not _is_num(n) or n <= 0 for n in axis) or len(set(axis)) != len(axis):
            raise ValueError("Expected distinct positive integer workload sizes")
    tier = resolve_calibration_tier(cluster, tuning_digests, requested_tier=calibration_tier)
    bands = TIER_BAND_FLOORS_PCT[tier]
    metrics = (
        dict(evaluated_metrics)
        if evaluated_metrics is not None
        else dict(adapter.evaluate(candidate, cluster, fabric, graph, tuning_digests=tuning_digests))
    )

    _numeric_fields(metrics, ("decode_c1_base_tok_s", "decode_c1_speculative_tok_s", "c1_tok_s", "c4_tok_s",
                              "prefill_tok_s", "accept_prior", "accept_band_pct"))
    if metrics.get("max_slots") is not None:
        validate_workload({"slots": metrics["max_slots"]})
    for name in ("decode_batch_tok_s", "prefill_by_prompt", "node_memory_gib", "theoretical_bound"):
        if metrics.get(name) is not None and not isinstance(metrics[name], Mapping):
            raise ValueError(f"{name} must be a mapping")
    c1_base = float(metrics.get("decode_c1_base_tok_s") or metrics.get("c1_tok_s") or 0.0)
    if c1_base <= 0.0:
        raise ValueError("Adapter evaluate() must produce positive decode_c1_base_tok_s / c1_tok_s")

    spec_block: dict[str, Any] | None = None
    spec_tok = metrics.get("decode_c1_speculative_tok_s")
    if isinstance(spec_tok, (int, float)) and float(spec_tok) > 0.0:
        accept_prior = float(metrics.get("accept_prior") or (float(spec_tok) / c1_base))
        accept_band_pct = float(metrics.get("accept_band_pct") or 12.0)
        spec_block = {
            "tok_s": round(float(spec_tok), 3),
            "band_pct": bands["decode_c1_speculative"],
            "accept_prior": round(accept_prior, 4),
            "accept_band_pct": round(accept_band_pct, 2),
        }

    # Batch decode predictions for every C <= max_slots
    max_slots = int(metrics.get("max_slots") or candidate.get("slots") or 16)
    raw_batch = metrics.get("decode_batch_tok_s") or {}
    _numeric_fields(raw_batch, raw_batch)
    decode_batch: dict[str, dict[str, float]] = {}
    for c_val in batch_concurrencies:
        if c_val > max_slots:
            continue
        tok = raw_batch.get(str(c_val), raw_batch.get(c_val))
        if tok is None:
            # Conservative fallback scaling if adapter only supplied C=4 or C=1
            c4 = metrics.get("c4_tok_s")
            if isinstance(c4, (int, float)) and float(c4) > 0.0 and c_val == 4:
                tok = float(c4)
            else:
                tok = c1_base * min(float(c_val), 1.0 + 0.55 * float(c_val - 1))
        decode_batch[str(c_val)] = {
            "tok_s": round(float(tok), 3),
            "band_pct": bands["decode_batch"],
        }

    # Prefill predictions at requested prompt lengths
    raw_prefill = metrics.get("prefill_by_prompt") or {}
    base_pf_tok_s = float(metrics.get("prefill_tok_s") or max(c1_base * 8.0, 100.0))
    prefill_rows: list[dict[str, Any]] = []
    bound_prefill_rows: list[dict[str, Any]] = []
    for ptoks in prompt_lengths:
        row_in = raw_prefill.get(str(ptoks), raw_prefill.get(ptoks))
        if row_in is not None:
            _numeric_fields(row_in, ("cold_tok_s", "cold_ttft_s", "warm_ttft_s", "bound_tok_s", "bound_ttft_s"))
            cold_tok_s = float(row_in.get("cold_tok_s") or base_pf_tok_s)
            cold_ttft_s = float(row_in.get("cold_ttft_s") or (float(ptoks) / max(cold_tok_s, 1e-6)))
            warm_ttft_s = row_in.get("warm_ttft_s")
            bound_tok_s = row_in.get("bound_tok_s")
            bound_ttft_s = row_in.get("bound_ttft_s")
        else:
            # Mild O(L^2) attention slowdown penalty above 8K tokens when adapter gives scalar prefill_tok_s
            quad_penalty = 1.0 / (1.0 + 0.06 * max(0.0, (float(ptoks) / 8192.0) - 1.0))
            cold_tok_s = base_pf_tok_s * quad_penalty
            cold_ttft_s = float(ptoks) / max(cold_tok_s, 1e-6)
            warm_ttft_s = None
            bound_tok_s = None
            bound_ttft_s = None
        row_doc: dict[str, Any] = {
            "prompt_tokens": int(ptoks),
            "cold_tok_s": round(cold_tok_s, 2),
            "cold_ttft_s": round(cold_ttft_s, 4),
            "band_pct": bands["prefill"],
            "warm_ttft_s": None if warm_ttft_s is None else round(float(warm_ttft_s), 4),
            "warm_band_pct": None if warm_ttft_s is None else bands["warm_ttft"],
        }
        if isinstance(bound_tok_s, (int, float)) and float(bound_tok_s) > 0.0:
            bt = float(bound_tok_s)
            btt = float(bound_ttft_s) if isinstance(bound_ttft_s, (int, float)) and float(bound_ttft_s) > 0.0 else (float(ptoks) / bt)
            row_doc["bound_tok_s"] = round(bt, 2)
            row_doc["bound_ttft_s"] = round(btt, 4)
            bound_prefill_rows.append(
                {
                    "prompt_tokens": int(ptoks),
                    "bound_tok_s": round(bt, 2),
                    "bound_ttft_s": round(btt, 4),
                }
            )
        prefill_rows.append(row_doc)

    # Generic per-node peak memory footprint
    raw_mem = metrics.get("node_memory_gib") or {}
    node_memory_gib: dict[str, dict[str, Any]] = {}
    if raw_mem:
        for nid, mv in sorted(raw_mem.items()):
            _numeric_fields(mv, ("device_peak_gib", "host_rss_gib"))
            node_memory_gib[str(nid)] = {
                "device_peak_gib": round(float(mv.get("device_peak_gib") or 0.0), 3),
                "host_rss_gib": None if mv.get("host_rss_gib") is None else round(float(mv["host_rss_gib"]), 3),
                "band_pct": bands["memory"],
            }
    else:
        for n in cluster.get("nodes") or []:
            if isinstance(n, Mapping) and n.get("id"):
                node_memory_gib[str(n["id"])] = {
                    "device_peak_gib": 0.0,
                    "host_rss_gib": None,
                    "band_pct": bands["memory"],
                }

    doc: dict[str, Any] = {
        "schema": PREDICTED_BENCHMARK_SCHEMA,
        "source": "predicted",
        "priors_version": SOLVER_PRIORS_VERSION,
        "calibration_tier": tier,
        "decode_c1": {
            "base": {
                "tok_s": round(c1_base, 3),
                "band_pct": bands["decode_c1_base"],
            },
            "speculative": spec_block,
        },
        "decode_batch": decode_batch,
        "prefill": prefill_rows,
        "node_memory_gib": node_memory_gib,
    }
    raw_bound = metrics.get("theoretical_bound")
    if raw_bound is not None:
        _numeric_fields(raw_bound, ("decode_c1_base_tok_s", "expert_occupancy", "prefill_pass_rows"))
    if raw_bound is not None or bound_prefill_rows:
        tb: dict[str, Any] = {
            "efficiency": 1.0,
            "decode_c1_base_tok_s": (
                None
                if raw_bound is None or raw_bound.get("decode_c1_base_tok_s") is None
                else round(float(raw_bound["decode_c1_base_tok_s"]), 3)
            ),
            "prefill": bound_prefill_rows,
        }
        if raw_bound is not None:
            for meta_k in ("prefill_pass_rows", "expert_occupancy", "calibration_source"):
                if meta_k in raw_bound:
                    tb[meta_k] = raw_bound[meta_k]
        doc["theoretical_bound"] = tb
    errs = validate_predicted_benchmark(doc)
    if errs:
        raise ValueError(f"Generated predicted_benchmark.v1 failed validation: {errs}")
    return doc
