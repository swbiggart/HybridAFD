# SPDX-License-Identifier: Apache-2.0
"""Layer 3 pure, data-free BYO-eval Thresholded Saturating Pareto Utility recommender (`--goal intelligence|balanced_iq|pareto`).

FabricTune ships zero bundled opinionated model intelligence scores; callers must supply
an explicit `fabrictune.model_intelligence.v1` JSON file or mapping.
"""
from __future__ import annotations

import copy
import datetime
import json
import math
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

from .schemas import _is_num, validate_model_intelligence
from .solver import TIER_ORDER, select_sibling_pool

WORKLOAD_PROFILES: dict[str, dict[str, float]] = {
    "interactive": {"min_tok_s": 20.0, "v_sat": 60.0},
    "coding": {"min_tok_s": 40.0, "v_sat": 80.0},
}
DEFAULT_V_REF = 20.0
DEFAULT_W_IQ = 1.0
DEFAULT_W_SPEED = 0.35
DEFAULT_MIN_CTX = 32768
DEFAULT_STALENESS_DAYS = 180


def load_intelligence_registry(
    path: str | Path | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and validate an explicit user-supplied `fabrictune.model_intelligence.v1` registry.

    FabricTune ships zero bundled opinionated intelligence scores (pure BYO-eval).
    Callers must pass either a filesystem path to a `fabrictune.model_intelligence.v1` JSON
    file or an explicit registry dict conforming to that schema.
    """
    if path is None:
        raise ValueError(
            "FabricTune ships zero bundled opinionated intelligence scores; "
            "supply an explicit user intelligence file path or registry dict "
            "(schema `fabrictune.model_intelligence.v1`)."
        )
    if isinstance(path, Mapping):
        doc = copy.deepcopy(dict(path))
    elif isinstance(path, (str, Path)):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"User-supplied intelligence registry file not found: {p}. "
                "FabricTune ships zero bundled opinionated intelligence scores; "
                "supply an explicit `fabrictune.model_intelligence.v1` JSON file."
            )
        doc = json.loads(p.read_text(encoding="utf-8"))
    else:
        raise TypeError(
            f"Expected a path (str | Path) or registry mapping for `path`, got {type(path).__name__}"
        )

    errs = validate_model_intelligence(doc)
    if errs:
        raise ValueError(f"model_intelligence failed validation: {errs}")
    return doc


def _parse_utc(ts: str) -> datetime.datetime:
    return datetime.datetime.strptime(ts.split(".")[0].rstrip("Z"), "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=datetime.timezone.utc
    )


def check_intelligence_staleness(
    registry: Mapping[str, Any],
    *,
    now_utc: datetime.datetime | None = None,
    max_age_days: int | None = None,
) -> list[dict[str, Any]]:
    """Return non-blocking staleness warnings for entries older than `max_age_days` (default 180)."""
    now = now_utc or datetime.datetime.now(datetime.timezone.utc)
    limit = int(max_age_days if max_age_days is not None else registry.get("staleness_days", DEFAULT_STALENESS_DAYS))
    warnings: list[dict[str, Any]] = []
    for repo_id, entry in sorted((registry.get("models") or {}).items()):
        if not isinstance(entry, Mapping):
            continue
        raw_ts = entry.get("retrieved_at_utc")
        if not isinstance(raw_ts, str):
            continue
        try:
            age_days = (now - _parse_utc(raw_ts)).days
        except ValueError:
            continue
        if age_days > limit:
            warnings.append(
                {
                    "repo_id": repo_id,
                    "retrieved_at_utc": raw_ts,
                    "age_days": age_days,
                    "max_age_days": limit,
                    "warning": f"{repo_id} intelligence entry is {age_days} days old (> {limit} days).",
                }
            )
    return warnings


def resolve_effective_iq(
    repo_id: str,
    quant: str,
    quality_tier: str,
    registry: Mapping[str, Any],
    *,
    iq_domain: str = "composite",
) -> dict[str, Any]:
    """Resolve Effective IQ on a single comparable `(source_id, scale_id)` without double-penalizing `reference_quant`."""
    domains = registry.get("domains") or {}
    if iq_domain not in domains:
        raise ValueError(f"Unknown iq_domain {iq_domain!r}; expected one of {sorted(domains)}")
    dom_spec = domains[iq_domain]
    req_source = dom_spec["source_id"]
    req_scale = dom_spec["scale_id"]

    entry = (registry.get("models") or {}).get(repo_id)
    if not isinstance(entry, Mapping):
        return {
            "ranked": False,
            "unranked_reason": f"unranked: missing entry for {repo_id}",
            "effective_iq": None,
            "source_id": req_source,
            "scale_id": req_scale,
        }

    # Enforce strict single-scale comparability
    if entry.get("status") != "ranked":
        return {
            "ranked": False,
            "unranked_reason": str(entry.get("unranked_reason") or f"unranked: missing {req_source}"),
            "effective_iq": None,
            "source_id": req_source,
            "scale_id": req_scale,
            "reference_quant": entry.get("reference_quant"),
        }
    if entry.get("source_id") != req_source or entry.get("scale_id") != req_scale:
        return {
            "ranked": False,
            "unranked_reason": f"unranked: missing {req_source} (entry uses {entry.get('source_id')}/{entry.get('scale_id')})",
            "effective_iq": None,
            "source_id": req_source,
            "scale_id": req_scale,
        }

    raw_score = (entry.get("scores") or {}).get(iq_domain)
    if raw_score is None:
        return {
            "ranked": False,
            "unranked_reason": f"unranked: missing {req_source} score for domain {iq_domain!r}",
            "effective_iq": None,
            "source_id": req_source,
            "scale_id": req_scale,
        }

    ref_quant = str(entry.get("reference_quant") or "").upper()
    q_norm = str(quant or "").upper()
    ret_map = entry.get("retention") or {}
    if q_norm == ref_quant:
        factor = 1.0
        ref_ent = ret_map.get(q_norm)
        if isinstance(ref_ent, Mapping) and ref_ent.get("retention_source") in ("cited_eval", "heuristic_default"):
            ret_source = str(ref_ent["retention_source"])
        else:
            ret_source = "cited_eval"
    elif q_norm in ret_map and isinstance(ret_map[q_norm], Mapping):
        factor = float(ret_map[q_norm]["factor"])
        ret_source = str(ret_map[q_norm].get("retention_source") or "heuristic_default")
    else:
        tier_defaults = registry.get("heuristic_tier_retention_defaults") or {
            "tier_a": 1.0,
            "tier_b": 0.995,
            "tier_c": 0.985,
            "tier_d": 0.950,
        }
        factor = float(tier_defaults.get(quality_tier.lower(), 0.98))
        ret_source = "heuristic_default"

    eff_iq = round(float(raw_score) * factor, 6)
    if not math.isfinite(eff_iq):
        raise ValueError("Nonfinite effective score")
    return {
        "ranked": True,
        "raw_iq": float(raw_score),
        "retention_factor": round(factor, 4),
        "retention_source": ret_source,
        "reference_quant": ref_quant,
        "effective_iq": eff_iq,
        "source_id": req_source,
        "scale_id": req_scale,
        "retrieved_at_utc": entry.get("retrieved_at_utc"),
    }


def compute_saturating_utility(
    effective_iq: float,
    active_tok_s: float,
    *,
    workload_profile: str = "interactive",
    w_iq: float = DEFAULT_W_IQ,
    w_speed: float = DEFAULT_W_SPEED,
    v_ref: float = DEFAULT_V_REF,
) -> tuple[float, float]:
    """Compute `(speed_norm, U_balanced_iq)` with saturating log speed curve and 6-decimal quantization."""
    if workload_profile not in WORKLOAD_PROFILES:
        raise ValueError(f"Unknown workload_profile {workload_profile!r}; expected {sorted(WORKLOAD_PROFILES)}")
    v_sat = WORKLOAD_PROFILES[workload_profile]["v_sat"]
    v = max(0.0, float(active_tok_s))
    speed_norm = min(1.0, math.log(1.0 + v / v_ref) / math.log(1.0 + v_sat / v_ref))
    try:
        u_val = round((float(effective_iq) ** float(w_iq)) * (speed_norm ** float(w_speed)), 6)
    except OverflowError as exc:
        raise ValueError("Score or weight exceeds the utility range") from exc
    if not math.isfinite(u_val):
        raise ValueError("Nonfinite utility")
    return round(speed_norm, 6), u_val


def compute_2d_pareto_frontier(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return exact 2D non-dominated frontier over `(effective_iq, active_c1_tok_s)` sorted by IQ descending."""
    ordered = sorted(
        (dict(c) for c in candidates),
        key=lambda c: (
            -round(float(c["effective_iq"]), 6),
            -round(float(c["active_c1_tok_s"]), 6),
            str(c.get("model_id") or c.get("repo_id") or ""),
        ),
    )
    frontier: list[dict[str, Any]] = []
    best_speed = -1.0
    for c in ordered:
        spd = round(float(c["active_c1_tok_s"]), 6)
        if spd > best_speed:
            frontier.append(c)
            best_speed = spd
    return frontier


def recommend_pareto(
    candidates: Sequence[Mapping[str, Any]],
    *,
    goal: str = "pareto",
    workload_profile: str = "interactive",
    iq_domain: str = "composite",
    min_tok_s: float | None = None,
    floor_mode: str = "lower_band",
    min_ctx: int = DEFAULT_MIN_CTX,
    min_quality: str | None = None,
    allow_compressed: bool = False,
    all_quants: bool = False,
    w_iq: float = DEFAULT_W_IQ,
    w_speed: float = DEFAULT_W_SPEED,
    registry: Mapping[str, Any] | None = None,
    intelligence_file: str | Path | None = None,
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Execute the full Thresholded Saturating Pareto Utility workflow.

    Each input candidate dict represents a memory-feasible model+quant placement:
      - `repo_id`: canonical HF repo ID
      - `model_id` (optional): engine slug/label
      - `quant`: quant string (e.g. "BF16", "FP8", "MXFP4", "NVFP4")
      - `quality_tier`: "tier_a" | "tier_b" | "tier_c" | "tier_d"
      - `active_c1_tok_s`: active decode C=1 tok/s (speculative if active non-copy drafter else base)
      - `active_c1_band_pct`: calibrated error band % (e.g. 12.0 or 18.0)
      - `max_context_tokens`: usable context length
    """
    if goal not in ("intelligence", "balanced_iq", "pareto"):
        raise ValueError(f"Unsupported Pareto goal {goal!r}")
    if workload_profile not in WORKLOAD_PROFILES:
        raise ValueError(f"Unsupported workload_profile {workload_profile!r}")
    if floor_mode not in ("lower_band", "point"):
        raise ValueError(f"Unsupported floor_mode {floor_mode!r}; expected 'lower_band' or 'point'")
    for v in (w_iq, w_speed, min_tok_s if min_tok_s is not None else 0):
        if not _is_num(v) or v < 0:
            raise ValueError("Weights and speed floor must be finite and nonnegative")
    if type(min_ctx) is not int or min_ctx < 0:
        raise ValueError("Context floor must be a nonnegative integer")
    for row in candidates:
        band, ctx = row.get("active_c1_band_pct", 0), row.get("max_context_tokens", 0)
        if not _is_num(band) or not 0 <= band <= 100 or type(ctx) is not int or ctx < 0:
            raise ValueError("Invalid candidate speed band or context")

    explicit_max_tier_idx: int | None = None
    if min_quality is not None:
        mq_norm = str(min_quality).strip().lower()
        if mq_norm not in TIER_ORDER:
            raise ValueError(f"Unsupported min_quality {min_quality!r}; expected one of {sorted(TIER_ORDER)}")
        explicit_max_tier_idx = TIER_ORDER[mq_norm]

    reg = load_intelligence_registry(registry if registry is not None else intelligence_file)
    eff_min_tok_s = float(min_tok_s) if min_tok_s is not None else WORKLOAD_PROFILES[workload_profile]["min_tok_s"]

    # Step 0: Pillar 4 sibling-quant precedence per model family (`repo_id`) BEFORE cross-model ranking.
    # With all quants, retain the existing order of IQ resolution and explicit floors.
    step0_pool, exclusions = select_sibling_pool(
        candidates, min_quality=None if all_quants else min_quality,
        allow_compressed=allow_compressed, all_quants=all_quants,
    )

    # Step 1: Resolve Effective IQ and apply hard usability floors.
    feasible: list[dict[str, Any]] = []
    unranked: list[dict[str, Any]] = []
    near_misses: list[dict[str, Any]] = []

    for c in step0_pool:
        repo_id = str(c["repo_id"])
        quant = str(c.get("quant") or "")
        qtier = str(c.get("quality_tier") or "tier_c").lower()
        iq_info = resolve_effective_iq(repo_id, quant, qtier, reg, iq_domain=iq_domain)
        if not iq_info["ranked"]:
            unranked.append(
                {
                    "repo_id": repo_id,
                    "model_id": c.get("model_id", repo_id),
                    "quant": quant,
                    "reason": iq_info["unranked_reason"],
                }
            )
            continue

        tok_s = float(c["active_c1_tok_s"])
        band_pct = float(c.get("active_c1_band_pct") or 0.0)
        eff_speed = tok_s * (1.0 - band_pct / 100.0) if floor_mode == "lower_band" else tok_s
        ctx = int(c.get("max_context_tokens") or 0)
        t_idx = TIER_ORDER.get(qtier, 2)

        violations: list[str] = []
        constraints = []
        margin_score = 0.0
        if eff_speed < eff_min_tok_s:
            constraints.append(dict(reason="speed_floor", observed=eff_speed, required=eff_min_tok_s, mode=floor_mode))
            violations.append(
                f"speed {eff_speed:.2f} tok/s ({floor_mode}) < min_tok_s {eff_min_tok_s:.2f}"
            )
            margin_score += (eff_min_tok_s - eff_speed) / max(eff_min_tok_s, 1e-6)
        if ctx < min_ctx:
            constraints.append(dict(reason="context_floor", observed=ctx, required=min_ctx))
            violations.append(f"context {ctx} < min_ctx {min_ctx}")
            margin_score += (min_ctx - ctx) / max(float(min_ctx), 1.0)
        if explicit_max_tier_idx is not None and t_idx > explicit_max_tier_idx:
            constraints.append(dict(reason="quality_floor", observed=qtier, required=min_quality))
            violations.append(f"quality_tier {qtier} below min_quality {min_quality}")
            margin_score += float(t_idx - explicit_max_tier_idx)

        enriched = dict(c)
        enriched.update(
            {
                "effective_iq": iq_info["effective_iq"],
                "raw_iq": iq_info["raw_iq"],
                "retention_factor": iq_info["retention_factor"],
                "retention_source": iq_info["retention_source"],
                "reference_quant": iq_info["reference_quant"],
                "source_id": iq_info["source_id"],
                "scale_id": iq_info["scale_id"],
                "floor_checked_tok_s": round(eff_speed, 3),
            }
        )
        if violations:
            exclusions[c.get("model_id", repo_id)] = dict(reason=constraints[0]["reason"], constraints=constraints)
            near_misses.append(
                {
                    "repo_id": repo_id,
                    "model_id": c.get("model_id", repo_id),
                    "quant": quant,
                    "active_c1_tok_s": round(tok_s, 3),
                    "floor_checked_tok_s": round(eff_speed, 3),
                    "effective_iq": iq_info["effective_iq"],
                    "violated_constraints": violations,
                    "_miss_distance": round(margin_score, 6),
                }
            )
            continue

        speed_norm, u_bal = compute_saturating_utility(
            iq_info["effective_iq"],
            tok_s,
            workload_profile=workload_profile,
            w_iq=w_iq,
            w_speed=w_speed,
        )
        enriched["speed_norm"] = speed_norm
        enriched["u_balanced_iq"] = u_bal
        feasible.append(enriched)

    staleness_warnings = check_intelligence_staleness(reg, now_utc=now_utc)
    # Restrict staleness warnings to ranked candidates considered
    ranked_repos = {c["repo_id"] for c in feasible}
    active_staleness = [w for w in staleness_warnings if w["repo_id"] in ranked_repos]

    if not feasible:
        near_misses.sort(key=lambda m: (m["_miss_distance"], -float(m["effective_iq"] or 0.0), m["repo_id"]))
        top3 = [{k: v for k, v in m.items() if k != "_miss_distance"} for m in near_misses[:3]]
        return {
            "ok": False,
            "code": "ERR_NO_FEASIBLE_CANDIDATE",
            "goal": goal,
            "workload_profile": workload_profile,
            "iq_domain": iq_domain,
            "min_tok_s": eff_min_tok_s,
            "floor_mode": floor_mode,
            "min_ctx": min_ctx,
            "near_misses": top3,
            "exclusions": exclusions,
            "unranked": unranked,
            "staleness_warnings": active_staleness,
        }

    # Step 2: Exact 2D Pareto frontier over (Effective_IQ, active_c1_tok_s)
    frontier = compute_2d_pareto_frontier(feasible)

    # Step 3: Goal picks
    by_iq = sorted(feasible, key=lambda c: (c["effective_iq"], c["active_c1_tok_s"], str(c.get("model_id", ""))), reverse=True)

    def by_utility(c):
        return c["u_balanced_iq"], c["effective_iq"], c["active_c1_tok_s"]

    by_score = sorted(feasible, key=by_utility, reverse=True)
    smartest = by_iq[0]
    sweet_spot = max(frontier, key=by_utility)
    fastest = max(frontier, key=lambda c: (c["active_c1_tok_s"], c["effective_iq"]))

    if goal == "intelligence":
        winner = smartest
    elif goal == "balanced_iq":
        winner = by_score[0]
    else:
        winner = sweet_spot

    ordered = by_iq if goal == "intelligence" else by_score
    # The frontier representative of an exact tie can differ from input order.
    ordered = list(ordered)
    ordered.insert(0, ordered.pop(ordered.index(winner)))
    return {
        "ok": True,
        "goal": goal,
        "workload_profile": workload_profile,
        "iq_domain": iq_domain,
        "min_tok_s": eff_min_tok_s,
        "floor_mode": floor_mode,
        "min_ctx": min_ctx,
        "winner": winner,
        "picks": {
            "smartest_usable": smartest,
            "sweet_spot": sweet_spot,
            "fastest_usable": fastest,
        },
        "frontier": frontier,
        "ranked_candidates": by_score,
        "ranked_ids": [c.get("model_id", c["repo_id"]) for c in ordered],
        "exclusions": exclusions,
        "unranked": unranked,
        "staleness_warnings": active_staleness,
    }
