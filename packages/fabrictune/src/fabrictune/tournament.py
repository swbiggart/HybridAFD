# SPDX-License-Identifier: Apache-2.0
"""Layer 4 canonical Python deterministic ABBA micro-kernel tournament referee.

Implements the exact paired-win gate (`>= ceil(11/15 * N)`), 3-term noise floor
(`max(epsilon_us, rel_hysteresis, 1.5 * paired_iqr * sqrt(15 / max(15, N)))`),
incumbent hysteresis, and permutation-invariant canonical tie-breaking.
"""
from __future__ import annotations

import math
from typing import Any, Callable
from collections.abc import Mapping, Sequence

DEFAULT_EPSILON_US = 0.5
DEFAULT_HYSTERESIS_PCT = 1.5


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def compute_sample_stats(samples: Sequence[float]) -> dict[str, float]:
    """Compute median, mean, IQR, and CV% matching the native tournament referee."""
    vals = sorted(float(v) for v in samples if float(v) > 0.0)
    if not vals:
        return {"median_us": 0.0, "mean_us": 0.0, "iqr_us": 0.0, "cv_pct": 0.0}
    med = _percentile(vals, 0.50)
    q25 = _percentile(vals, 0.25)
    q75 = _percentile(vals, 0.75)
    iqr = max(0.0, q75 - q25)
    mean = sum(vals) / float(len(vals))
    cv_pct = 0.0
    if len(vals) > 1 and mean > 0.0:
        sq = sum((v - mean) ** 2 for v in vals)
        sd = math.sqrt(sq / float(len(vals) - 1))
        cv_pct = 100.0 * sd / mean
    return {
        "median_us": med,
        "mean_us": mean,
        "iqr_us": iqr,
        "cv_pct": cv_pct,
    }


def min_paired_wins_for_rounds(rounds: int) -> int:
    """Return the minimum paired wins required (`>= ceil(11/15 * N)`, clamped to `[1, N]`)."""
    if rounds <= 0:
        return 0
    req = int(math.ceil(11.0 * float(rounds) / 15.0))
    return min(rounds, max(1, req))


def count_paired_wins(cand_us: Sequence[float], inc_us: Sequence[float]) -> int:
    """Count paired rounds where `cand_us[r] < inc_us[r]` (both positive)."""
    wins = 0
    for c, i in zip(cand_us, inc_us):
        fc = float(c)
        fi = float(i)
        if fc > 0.0 and fi > 0.0 and fc < fi:
            wins += 1
    return wins


def canonical_cfg_key(cfg: Mapping[str, Any]) -> tuple[Any, ...]:
    """Deterministic canonical tie-break ordering for an opaque config dict.

    Supports both `(stages, sk, nw, mt, chunk_r)` split-K/warp configs and
    `(stage_x, k_unroll, sg_per_tg, rps)` tile configs; otherwise falls back
    to sorted `(key, value)` pairs.
    """
    if any(k in cfg for k in ("nw", "mt", "sk")):
        return (
            int(cfg.get("stages", 0)),
            int(cfg.get("sk", 1)),
            int(cfg.get("nw", 0)),
            int(cfg.get("mt", 0)),
            int(cfg.get("chunk_r", 0)),
        )
    if {"stage_x", "k_unroll", "sg_per_tg", "rps"}.issubset(cfg.keys()):
        return (
            int(cfg["stage_x"]),
            int(cfg["k_unroll"]),
            int(cfg["sg_per_tg"]),
            int(cfg["rps"]),
        )
    return tuple((str(k), cfg[k]) for k in sorted(cfg.keys()))


def beats_significantly(
    cand_us: Sequence[float],
    cand_stats: Mapping[str, float],
    inc_us: Sequence[float],
    inc_stats: Mapping[str, float],
    *,
    epsilon_us: float = DEFAULT_EPSILON_US,
    hysteresis_pct: float = DEFAULT_HYSTERESIS_PCT,
) -> bool:
    """Return True iff `cand` beats `inc` beyond the 3-term noise floor and 11/15 paired win gate."""
    diffs: list[float] = []
    wins = 0
    for c, i in zip(cand_us, inc_us):
        fc = float(c)
        fi = float(i)
        if fc > 0.0 and fi > 0.0:
            d = fi - fc
            diffs.append(d)
            if d > 0.0:
                wins += 1
    if not diffs or cand_stats["median_us"] <= 0.0 or inc_stats["median_us"] <= 0.0:
        return False
    diffs.sort()
    paired_med_us = _percentile(diffs, 0.50)
    paired_iqr_us = max(0.0, _percentile(diffs, 0.75) - _percentile(diffs, 0.25))
    req_wins = min_paired_wins_for_rounds(len(diffs))
    rel_floor_us = (hysteresis_pct / 100.0) * float(inc_stats["median_us"])
    se_scale = math.sqrt(15.0 / max(15.0, float(len(diffs))))
    iqr_floor_us = 1.5 * paired_iqr_us * se_scale
    noise_floor_us = max(epsilon_us, rel_floor_us, iqr_floor_us)
    return (paired_med_us > noise_floor_us) and (wins >= req_wins)


def select_deterministic_winner(
    candidates: Sequence[Mapping[str, Any]],
    *,
    default_cfg: Mapping[str, Any] | None = None,
    epsilon_us: float = DEFAULT_EPSILON_US,
    hysteresis_pct: float = DEFAULT_HYSTERESIS_PCT,
    key_fn: Callable[[Mapping[str, Any]], tuple[Any, ...]] = canonical_cfg_key,
) -> dict[str, Any]:
    """Permutation-invariant ABBA tournament winner selection.

    Each item in `candidates` is `{"cfg": {...}, "round_us": [float, ...]}`.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    stats = [compute_sample_stats(c["round_us"]) for c in candidates]
    def_idx: int | None = None
    if default_cfg is not None:
        def_key = key_fn(default_cfg)
        for i, c in enumerate(candidates):
            if key_fn(c["cfg"]) == def_key:
                def_idx = i
                break

    def faster_key(idx: int) -> tuple[float, tuple[Any, ...]]:
        return (stats[idx]["median_us"], key_fn(candidates[idx]["cfg"]))

    def _is_faster(a: int, b: int) -> bool:
        if abs(stats[a]["median_us"] - stats[b]["median_us"]) > 1e-12:
            return stats[a]["median_us"] < stats[b]["median_us"]
        return key_fn(candidates[a]["cfg"]) < key_fn(candidates[b]["cfg"])

    if def_idx is not None:
        pool = [
            i
            for i in range(len(candidates))
            if i != def_idx
            and beats_significantly(
                candidates[i]["round_us"],
                stats[i],
                candidates[def_idx]["round_us"],
                stats[def_idx],
                epsilon_us=epsilon_us,
                hysteresis_pct=hysteresis_pct,
            )
        ]
        if not pool:
            rounds = len(candidates[def_idx]["round_us"])
            others = [i for i in range(len(candidates)) if i != def_idx]
            if others:
                best_other = min(others, key=faster_key)
                paired_wins = count_paired_wins(candidates[def_idx]["round_us"], candidates[best_other]["round_us"])
                reason = (
                    "default_is_fastest"
                    if stats[def_idx]["median_us"] <= stats[best_other]["median_us"] + 1e-12
                    else "kept_default_within_hysteresis"
                )
            else:
                paired_wins = rounds
                reason = "default_is_fastest"
            return {
                "winner_idx": def_idx,
                "cfg": dict(candidates[def_idx]["cfg"]),
                "median_us": stats[def_idx]["median_us"],
                "stats": {
                    "iqr_us": round(stats[def_idx]["iqr_us"], 4),
                    "cv_pct": round(stats[def_idx]["cv_pct"], 4),
                    "paired_wins": paired_wins,
                    "paired_rounds": rounds,
                    "tie_break_reason": reason,
                },
            }
    else:
        pool = list(range(len(candidates)))

    fast_idx = pool[0]
    for idx in pool[1:]:
        if _is_faster(idx, fast_idx):
            fast_idx = idx

    equiv_margin_us = max(epsilon_us, (hysteresis_pct / 100.0) * stats[fast_idx]["median_us"])
    equiv = [
        idx
        for idx in pool
        if (
            idx == fast_idx
            or (stats[idx]["median_us"] - stats[fast_idx]["median_us"]) <= equiv_margin_us
        )
    ]
    win_idx = min(equiv, key=lambda idx: key_fn(candidates[idx]["cfg"]))
    rounds = len(candidates[win_idx]["round_us"])
    if def_idx is not None:
        paired_wins = count_paired_wins(candidates[win_idx]["round_us"], candidates[def_idx]["round_us"])
    else:
        others = [i for i in range(len(candidates)) if i != win_idx]
        if others:
            best_other = min(others, key=faster_key)
            paired_wins = count_paired_wins(candidates[win_idx]["round_us"], candidates[best_other]["round_us"])
        else:
            paired_wins = rounds
    reason = "canonical_tie_break" if len(equiv) > 1 else "clear_winner"
    return {
        "winner_idx": win_idx,
        "cfg": dict(candidates[win_idx]["cfg"]),
        "median_us": stats[win_idx]["median_us"],
        "stats": {
            "iqr_us": round(stats[win_idx]["iqr_us"], 4),
            "cv_pct": round(stats[win_idx]["cv_pct"], 4),
            "paired_wins": paired_wins,
            "paired_rounds": rounds,
            "tie_break_reason": reason,
        },
    }


def compare_stability_runs(run_docs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify 100% identical winning `cfg` across N independent tuning documents."""
    n_runs = len(run_docs)
    if n_runs == 0:
        return {"stability_verified": False, "stability_runs": 0, "mismatches": []}

    per_run_maps: list[dict[tuple[str, str, int], dict[str, Any]]] = []
    all_keys: set[tuple[str, str, int]] = set()
    for doc in run_docs:
        rmap: dict[tuple[str, str, int], dict[str, Any]] = {}
        for ent in doc.get("entries") or []:
            shape_k = str(ent.get("shape_key") or ent.get("shape") or "")
            key = (shape_k, str(ent["op"]), int(ent["batch"]))
            rmap[key] = dict(ent["cfg"])
            all_keys.add(key)
        per_run_maps.append(rmap)

    mismatches: list[dict[str, Any]] = []
    for key in sorted(all_keys):
        cfgs = [rmap.get(key) for rmap in per_run_maps]
        first = cfgs[0]
        if any(c != first for c in cfgs[1:]):
            mismatches.append({"shape_key": key[0], "op": key[1], "batch": key[2], "cfgs": cfgs})
    return {
        "stability_verified": len(mismatches) == 0,
        "stability_runs": n_runs,
        "mismatches": mismatches,
    }
