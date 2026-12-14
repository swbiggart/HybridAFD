# SPDX-License-Identifier: Apache-2.0
"""Layer 3 pure generic deterministic placement solver.

Owns goal aggregation (`c1`, `prefill`, `batch`, `context`, `balanced`), quantized
`round(score, 6)` composite scoring, `1.5%` equivalence-set incumbent hysteresis,
deterministic `adapter.tie_break_key` resolution, quality-tier fidelity guardrails,
and `fabrictune.placement_plan.v1` emission with `inputs_sha256`.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from .predictor import SOLVER_PRIORS_VERSION, predict_benchmark, resolve_calibration_tier, validate_workload
from .protocols import TopologyAdapter
from .schemas import PLACEMENT_PLAN_SCHEMA, _is_num, validate_placement_plan

PERF_GOALS = frozenset({"c1", "prefill", "batch", "context", "balanced"})
EQUIVALENCE_TOLERANCE = 0.015  # 1.5% relative tolerance
TIER_ORDER: dict[str, int] = {"tier_a": 0, "tier_b": 1, "tier_c": 2, "tier_d": 3}
TIER_A_MIN_SPEED_RATIO = 0.75


class NoFeasibleCandidateError(ValueError):
    """Raised when `solve_placement()` finds zero feasible candidates for the given hardware/constraints."""

    def __init__(self, message: str, *, reasons: Sequence[Mapping[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.code = "ERR_NO_FEASIBLE_CANDIDATE"
        self.reasons = [dict(r) for r in (reasons or ())]


def _normalize_for_hash(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_hash(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_hash(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalize_for_hash(v) for v in obj)
    return obj


_InputObserver = Callable[[Mapping[str, Any], str, str], None]
_observer: ContextVar[_InputObserver | None] = ContextVar("input_observer", default=None)


@contextmanager
def observe_input_hashes(callback: _InputObserver):
    """Expose canonical inputs to a local serializer only for the duration of this scope."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def compute_inputs_sha256(snapshot: Mapping[str, Any]) -> str:
    """Compute a deterministic canonical SHA-256 over a frozen solver input snapshot."""
    canonical = json.dumps(_normalize_for_hash(snapshot), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                           allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    observer = _observer.get()
    if observer is not None:
        observer(snapshot, canonical, digest)
    return digest


def score_goal(metrics: Mapping[str, Any], goal: str = "balanced") -> float:
    """Compute quantized 6-decimal composite utility score for pure-performance goals."""
    if goal not in PERF_GOALS:
        raise ValueError(f"Unsupported solver goal {goal!r}; expected one of {sorted(PERF_GOALS)}")

    db = metrics.get("decode_batch_tok_s")
    c4_raw = db.get("4", db.get(4)) if isinstance(db, Mapping) else None
    keys = ("decode_c1_active_tok_s", "decode_c1_speculative_tok_s", "decode_c1_base_tok_s",
            "c1_tok_s", "c4_tok_s", "prefill_tok_s", "max_context_tokens", "max_slots")
    for v in [c4_raw, *(metrics.get(k) for k in keys)]:
        if v is not None and (not _is_num(v) or v < 0):
            raise ValueError("Goal inputs must be finite and nonnegative")
    c1 = max(1e-6, float(metrics.get("decode_c1_active_tok_s") or metrics.get("decode_c1_speculative_tok_s") or metrics.get("decode_c1_base_tok_s") or metrics.get("c1_tok_s") or 1e-6))
    c4 = max(1e-6, float(c4_raw or metrics.get("c4_tok_s") or c1))
    pf = max(1e-6, float(metrics.get("prefill_tok_s") or c1))
    ctx_cap = max(1.0, float(metrics.get("max_context_tokens") or 32768.0))
    slots = max(1.0, float(metrics.get("max_slots") or 1.0))

    if goal == "c1":
        raw = c1
    elif goal == "prefill":
        raw = pf
    elif goal == "batch":
        raw = c4
    elif goal == "context":
        # Prioritize usable context capacity * slots, with slight speed tie-in
        raw = (ctx_cap * slots) * (c1 ** 0.05)
    else:
        # balanced: Tok(C=1)^0.45 * Tok(C=4)^0.30 * Tok_pf^0.25
        raw = (c1 ** 0.45) * (c4 ** 0.30) * (pf ** 0.25)

    if not _is_num(raw):
        raise ValueError("Goal score must be finite")
    return round(float(raw), 6)


def filter_sibling_quality_tiers(
    siblings: Sequence[Mapping[str, Any]],
    *,
    min_quality: str | None = None,
    allow_compressed: bool = False,
    exclusions: dict[str, dict[str, Any]] | None = None,
    all_quants: bool = False,
) -> list[dict[str, Any]]:
    """Apply quality-tier fidelity guardrails across sibling quantizations of one model family.

    Each sibling dict carries `quality_tier` (`tier_a`..`tier_d`) and `active_c1_tok_s`.
    Rules:
      1. If an explicit `min_quality` floor is given, enforce it strictly (`allow_compressed`
         never overrides an explicit `min_quality` higher than `tier_d`).
      2. Exclude `tier_d` whenever any `tier_a`..`tier_c` sibling fits (unless `allow_compressed=True`).
         When NO `tier_a`..`tier_c` sibling fits (Tier-D-only family or all Tier A-C OOM) and no
         explicit `min_quality` forbids `tier_d`, Tier D is unlocked.
      3. Prefer lossless `tier_a` over `tier_b` whenever `tier_a` fits AND achieves
         `>= 75%` of the fastest `tier_b` sibling's `C=1` speed. When `tier_a` fails
         this threshold, drop `tier_a` from the preferred sibling pool so `tier_b`/`tier_c` wins.
    """
    if not siblings:
        return []

    explicit_max_idx: int | None = None
    if min_quality is not None:
        mq_norm = str(min_quality).strip().lower()
        if mq_norm not in TIER_ORDER:
            raise ValueError(f"Unsupported min_quality {min_quality!r}; expected one of {sorted(TIER_ORDER)}")
        explicit_max_idx = TIER_ORDER[mq_norm]

    def exclude(row, reason, **details):
        if exclusions is not None:
            exclusions[row.get("model_id", row.get("repo_id"))] = dict(
                reason=reason, constraints=[dict(reason=reason, **details)])

    pool = [dict(s) for s in siblings]
    if explicit_max_idx is not None:
        kept = []
        for row in pool:
            tier = str(row.get("quality_tier", "tier_c")).lower()
            if TIER_ORDER.get(tier, 2) > explicit_max_idx:
                exclude(row, "quality_floor", observed=tier, required=min_quality)
            else:
                kept.append(row)
        pool = kept
    if all_quants or not pool:
        return pool

    non_d = [s for s in pool if str(s.get("quality_tier", "tier_c")).lower() in ("tier_a", "tier_b", "tier_c")]
    if non_d and not allow_compressed:
        for row in pool:
            if row not in non_d:
                exclude(row, "compressed_guard", observed=row.get("quality_tier"), required="tier_c")
        pool = non_d

    tier_a = [s for s in pool if str(s.get("quality_tier", "")).lower() == "tier_a"]
    tier_b = [s for s in pool if str(s.get("quality_tier", "")).lower() == "tier_b"]
    if tier_a and tier_b:
        best_a = max(float(s.get("active_c1_tok_s") or 0.0) for s in tier_a)
        best_b = max(float(s.get("active_c1_tok_s") or 0.0) for s in tier_b)
        if best_b > 0.0:
            if best_a >= TIER_A_MIN_SPEED_RATIO * best_b:
                return tier_a
            # Tier A failed >= 75% of Tier B speed: drop Tier A so Tier B/C wins
            pool = [s for s in pool if str(s.get("quality_tier", "")).lower() != "tier_a"]

    return pool


def select_best_sibling_quant(
    siblings: Sequence[Mapping[str, Any]],
    *,
    min_quality: str | None = None,
    allow_compressed: bool = False,
    exclusions: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return the single quality-preferred sibling quant for a model family."""
    eligible = filter_sibling_quality_tiers(
        siblings,
        min_quality=min_quality,
        allow_compressed=allow_compressed,
        exclusions=exclusions,
    )
    if not eligible:
        return None
    if any(str(s.get("quality_tier", "")).lower() == "tier_a" for s in eligible):
        eligible.sort(
            key=lambda s: (
                TIER_ORDER.get(str(s.get("quality_tier", "tier_c")).lower(), 2),
                -round(float(s.get("active_c1_tok_s") or 0.0), 6),
                str(s.get("quant") or ""),
            )
        )
    else:
        eligible.sort(
            key=lambda s: (
                -round(float(s.get("active_c1_tok_s") or 0.0), 6),
                TIER_ORDER.get(str(s.get("quality_tier", "tier_c")).lower(), 2),
                str(s.get("quant") or ""),
            )
        )
    best = eligible[0]
    if exclusions is not None:
        for row in siblings:
            key = row.get("model_id", row.get("repo_id"))
            if key != best.get("model_id", best.get("repo_id")):
                info = dict(reason="sibling_precedence", preferred=best.get("model_id"),
                            tier_a_min_speed_ratio=TIER_A_MIN_SPEED_RATIO,
                            observed=row.get("active_c1_tok_s"), preferred_tok_s=best.get("active_c1_tok_s"))
                exclusions.setdefault(key, dict(reason="sibling_precedence", constraints=[info]))
    return best


def select_sibling_pool(
    candidates: Sequence[Mapping[str, Any]], *, min_quality: str | None = None,
    allow_compressed: bool = False, all_quants: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Apply family precedence once, retaining stable order and the reason for each exclusion."""
    families: dict[str, list[Mapping[str, Any]]] = {}
    for row in candidates:
        value = row.get("active_c1_tok_s")
        if not _is_num(value) or value < 0:
            raise ValueError("Candidate speed must be finite and nonnegative")
        families.setdefault(row["repo_id"], []).append(row)
    pool: list[dict[str, Any]] = []
    exclusions: dict[str, dict[str, Any]] = {}
    for family in (families if all_quants else sorted(families)):
        if all_quants:
            pool.extend(filter_sibling_quality_tiers(families[family], min_quality=min_quality,
                                                     all_quants=True, exclusions=exclusions))
        else:
            best = select_best_sibling_quant(families[family], min_quality=min_quality,
                                             allow_compressed=allow_compressed, exclusions=exclusions)
            if best is not None:
                pool.append(best)
    return pool, exclusions


def solve_placement(
    cluster: Mapping[str, Any],
    fabric: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    adapter: TopologyAdapter,
    *,
    goal: str = "balanced",
    constraints: Mapping[str, Any] | None = None,
    tuning_digests: Mapping[str, Any] | None = None,
    incumbent_candidate: Mapping[str, Any] | None = None,
    equivalence_tol: float = EQUIVALENCE_TOLERANCE,
    include_predicted_benchmark: bool = True,
    prompt_lengths: Sequence[int] = (8192, 32768),
    calibration_tier: str | None = None,
) -> dict[str, Any]:
    """Run the pure generic deterministic placement solver and emit `fabrictune.placement_plan.v1`."""
    cons = dict(constraints or {})
    validate_workload(cons)
    if not _is_num(equivalence_tol) or not 0 <= equivalence_tol <= 1:
        raise ValueError("Expected an equivalence tolerance in [0, 1]")
    raw_candidates = list(adapter.enumerate(cluster, fabric, graph, cons))

    feasible: list[tuple[dict[str, Any], dict[str, Any], float, tuple[Any, ...]]] = []
    infeasible_reasons: list[dict[str, Any]] = []
    for cand in raw_candidates:
        validate_workload(cand)
        ok, reason = adapter.is_feasible(cand, cluster, fabric, graph, cons)
        if not ok:
            infeasible_reasons.append({"candidate": dict(cand), "reason": reason or "infeasible"})
            continue
        metrics = dict(adapter.evaluate(cand, cluster, fabric, graph, tuning_digests=tuning_digests))
        score = score_goal(metrics, goal=goal)
        tb_key = tuple(adapter.tie_break_key(cand, metrics))
        feasible.append((dict(cand), metrics, score, tb_key))

    if not feasible:
        raise NoFeasibleCandidateError(
            f"No feasible placement candidates for adapter={adapter.name!r} "
            f"(evaluated {len(raw_candidates)}, first reason={infeasible_reasons[0]['reason'] if infeasible_reasons else 'none'})",
            reasons=infeasible_reasons,
        )

    score_max = max(item[2] for item in feasible)
    cutoff = round(score_max * (1.0 - equivalence_tol), 6)
    equiv = [item for item in feasible if item[2] >= cutoff]

    chosen: tuple[dict[str, Any], dict[str, Any], float, tuple[Any, ...]] | None = None
    selection_reason = "best_score_tie_break"

    if incumbent_candidate is not None:
        inc_canon = json.dumps(incumbent_candidate, sort_keys=True, separators=(",", ":"))
        for item in equiv:
            if json.dumps(item[0], sort_keys=True, separators=(",", ":")) == inc_canon:
                chosen = item
                selection_reason = "kept_incumbent_within_hysteresis"
                break

    if chosen is None:
        equiv.sort(key=lambda item: item[3])
        chosen = equiv[0]
        if len(equiv) == 1:
            selection_reason = "clear_winner"

    win_cand, win_metrics, win_score, _ = chosen

    resolved_tier = resolve_calibration_tier(cluster, tuning_digests, requested_tier=calibration_tier)
    snapshot = {
        "adapter": adapter.name,
        "goal": goal,
        "priors_version": SOLVER_PRIORS_VERSION,
        "calibration_tier": resolved_tier,
        "cluster": cluster,
        "fabric": list(fabric),
        "graph": dict(graph),
        "constraints": cons,
        "tuning_digests": tuning_digests or {},
        "incumbent_candidate": dict(incumbent_candidate) if incumbent_candidate is not None else None,
        "equivalence_tol": float(equivalence_tol),
        "prompt_lengths": [int(p) for p in prompt_lengths],
    }
    inputs_sha = compute_inputs_sha256(snapshot)

    predicted_block = None
    if include_predicted_benchmark:
        predicted_block = predict_benchmark(
            cluster,
            fabric,
            graph,
            adapter,
            win_cand,
            tuning_digests=tuning_digests,
            calibration_tier=calibration_tier,
            prompt_lengths=prompt_lengths,
            evaluated_metrics=win_metrics,
        )

    plan: dict[str, Any] = {
        "schema": PLACEMENT_PLAN_SCHEMA,
        "adapter": adapter.name,
        "goal": goal,
        "inputs_sha256": inputs_sha,
        "selection_reason": selection_reason,
        "composite_score": win_score,
        "equivalence_set_size": len(equiv),
        "nodes": [dict(n) for n in (cluster.get("nodes") or [])],
        "links": [dict(lk) for lk in fabric],
        "assignments": adapter.to_assignments(win_cand, cluster, graph),
        "predicted_benchmark": predicted_block,
        "adapter_config": adapter.to_adapter_config(win_cand, win_metrics),
    }
    errs = validate_placement_plan(plan)
    if errs:
        raise ValueError(f"Generated placement_plan.v1 failed validation: {errs}")
    return plan
