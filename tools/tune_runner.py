#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HybridAFD multi-quant Metal 4 Autotuning runner & tuning-table generator.

Pure Python 3.9+ stdlib wrapper around `metal/tune_metal.mm`:
  1. Detects local Apple Silicon chip name (`sysctl -n machdep.cpu.brand_string`).
  2. Compiles `metal/tune_metal.mm` into `.build/bin/hybridafd-tune-metal` if missing (or when `--rebuild` is passed).
  3. Runs `--mode verify-zero-overhead` to prove zero overhead & 100% bit-exact parity.
  4. Runs `--mode tune` across requested quant families, shapes, and batch buckets.
  5. Writes `tuning/<chip_slug>_<quant>.json` (`schema: "hybridafd.tuning.v1"`).
  6. Runs `--mode replay-tuning` to prove fast (< 50 ms) startup specialization & exact replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from cli.schemas import TUNING_SCHEMA  # noqa: E402

DRIVER_SRC = REPO_ROOT / "metal" / "tune_metal.mm"
DRIVER_BIN = REPO_ROOT / ".build" / "bin" / "hybridafd-tune-metal"
TUNING_DIR = REPO_ROOT / "tuning"

SCHEMA_VERSION = TUNING_SCHEMA
QUANT_FAMILIES: tuple[str, ...] = ("affine4", "affine8", "mxfp4", "nvfp4")
DEFAULT_SHAPES = ("moe_d4096_i1024_g64", "moe_d3072_i1536_g64")
DEFAULT_BATCHES = (1, 2, 4, 8, 16)
DEFAULT_INTERLEAVED_ROUNDS = 15
DEFAULT_HYSTERESIS_PCT = 1.5
DEFAULT_EPSILON_US = 0.5
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

QUANT_DEFAULTS: dict[str, dict[str, Any]] = {
    "affine4": {
        "tag": "affine4_g64",
        "shapes": ("moe_d4096_i1024_g64", "moe_d3072_i1536_g64"),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "affine4_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "affine4_moe.metal",
    },
    "affine8": {
        "tag": "affine8_g64",
        "shapes": ("qwen35_122b",),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "affine8_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "affine8_moe.metal",
    },
    "mxfp4": {
        "tag": "mxfp4_g32",
        "shapes": ("dsv41",),
        "verify_shapes": ("dsv41", "mxfp4_ptrs_swiglu", "mxfp4_ptrs_clamped", "mxfp4_ptrs_oai", "mxfp4_ptrs_relu2"),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "mxfp4_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "mxfp4_moe.metal",
    },
    "nvfp4": {
        "tag": "nvfp4_g16",
        "shapes": ("minimax_m3", "nemotron3_super", "moe_d2304_i1152_softcap"),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "nvfp4_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "nvfp4_moe.metal",
    },
}


def available_quant_families() -> list[str]:
    """Return quant families whose baseline and tier-1 Metal shaders both exist on disk."""
    return [
        q
        for q in QUANT_FAMILIES
        if QUANT_DEFAULTS[q]["baseline"].is_file() and QUANT_DEFAULTS[q]["tier1"].is_file()
    ]


def resolve_quant_spec(quant: str) -> dict[str, Any]:
    """Resolve short or schema quant name to its canonical `QUANT_DEFAULTS` entry."""
    norm = quant.strip().lower()
    aliases = {
        "affine4": "affine4",
        "affine4_g64": "affine4",
        "affine8": "affine8",
        "affine8_g64": "affine8",
        "mxfp4": "mxfp4",
        "mxfp4_g32": "mxfp4",
        "nvfp4": "nvfp4",
        "nvfp4_g16": "nvfp4",
    }
    key = aliases.get(norm)
    if key is None:
        raise ValueError(f"Unsupported quant family {quant!r} (expected one of {QUANT_FAMILIES})")
    return {"name": key, **QUANT_DEFAULTS[key]}


def sanitize_chip_slug(brand_string: str) -> str:
    """Convert `sysctl machdep.cpu.brand_string` to a clean filesystem slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", brand_string.strip().lower()).strip("_")
    return slug or "apple_silicon"


def detect_apple_chip(run_fn: Any = subprocess.run) -> tuple[str, str]:
    """Return `(brand_string, chip_slug)` via sysctl."""
    proc = run_fn(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    brand = (proc.stdout or "").strip() if proc.returncode == 0 else "Apple Silicon"
    if not brand:
        brand = "Apple Silicon"
    return brand, sanitize_chip_slug(brand)


def ensure_driver_built(
    driver_src: Path = DRIVER_SRC,
    driver_bin: Path = DRIVER_BIN,
    force_rebuild: bool = False,
    run_fn: Any = subprocess.run,
) -> Path:
    """Compile `metal/tune_metal.mm` with Apple clang++ if missing or explicitly forced.

    Does not auto-rebuild solely on `mtime < driver_src.mtime`, so prebuilt release
    tarballs (which preserve archive timestamps) are never silently overwritten.
    """
    driver_bin.parent.mkdir(parents=True, exist_ok=True)
    needs_build = force_rebuild or not (driver_bin.is_file() and os.access(driver_bin, os.X_OK))
    if not needs_build:
        return driver_bin
    cmd = [
        "/usr/bin/clang++",
        "-O3",
        "-std=c++17",
        "-fobjc-arc",
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        str(driver_src),
        "-o",
        str(driver_bin),
    ]
    proc = run_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile {driver_src.name}:\n{proc.stderr}")
    return driver_bin


def expand_metal_source(path: Path, depth: int = 0) -> str:
    """Recursively expand `#include "..."` directives identically to `metal/tune_metal.mm`."""
    if depth > 4:
        return ""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    if not raw:
        return ""
    # Match C++ std::getline(iss, line) line splitting verbatim.
    lines = raw.split("\n")
    if raw.endswith("\n"):
        lines = lines[:-1]
    base_dir = path.parent
    out_parts: list[str] = []
    for line in lines:
        trimmed = line.lstrip(" \t")
        if trimmed.startswith('#include "'):
            q_end = trimmed.find('"', 10)
            if q_end != -1:
                rel = trimmed[10:q_end]
                inc_path = base_dir / rel
                if not inc_path.is_file():
                    fallback = REPO_ROOT / "metal" / "kernels" / Path(rel).name
                    if fallback.is_file():
                        inc_path = fallback
                inc_src = expand_metal_source(inc_path, depth + 1)
                if inc_src:
                    out_parts.append(inc_src + "\n")
                    continue
        out_parts.append(line + "\n")
    return "".join(out_parts)


def compute_shader_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest over the expanded Metal shader (including `#include` files)."""
    expanded = expand_metal_source(path)
    if not expanded:
        raise FileNotFoundError(f"Failed to read Metal shader source: {path}")
    return hashlib.sha256(expanded.encode("utf-8")).hexdigest()


def canonical_cfg_key(cfg: dict[str, Any]) -> tuple[int, ...]:
    """Permutation-invariant canonical tie-break key (simpler config sorts earlier)."""
    if any(k in cfg for k in ("nw", "mt", "sk")):
        return (
            int(cfg.get("stages", 0)),
            int(cfg.get("sk", 1)),
            int(cfg.get("nw", 0)),
            int(cfg.get("mt", 0)),
            int(cfg.get("chunk_r", 0)),
        )
    return (
        int(cfg["stage_x"]),
        int(cfg["k_unroll"]),
        int(cfg["sg_per_tg"]),
        int(cfg["rps"]),
    )


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = p * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, int(math.ceil(pos)))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_sample_stats(samples_us: Sequence[float]) -> dict[str, float]:
    """Compute median, min, p90, Q1, Q3, IQR, mean, and CV% matching `metal/tune_metal.mm`."""
    vals = sorted(float(v) for v in samples_us if isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0)
    if not vals:
        return {
            "median_us": 0.0,
            "min_us": 0.0,
            "p90_us": 0.0,
            "q1_us": 0.0,
            "q3_us": 0.0,
            "iqr_us": 0.0,
            "mean_us": 0.0,
            "cv_pct": 0.0,
        }
    q1 = _percentile(vals, 0.25)
    q3 = _percentile(vals, 0.75)
    mean_v = sum(vals) / len(vals)
    cv_pct = 0.0
    if len(vals) > 1 and mean_v > 0.0:
        var = sum((v - mean_v) ** 2 for v in vals) / (len(vals) - 1)
        cv_pct = 100.0 * math.sqrt(var) / mean_v
    return {
        "median_us": _percentile(vals, 0.50),
        "min_us": vals[0],
        "p90_us": _percentile(vals, 0.90),
        "q1_us": q1,
        "q3_us": q3,
        "iqr_us": max(0.0, q3 - q1),
        "mean_us": mean_v,
        "cv_pct": cv_pct,
    }


def min_paired_wins_for_rounds(rounds: int) -> int:
    if rounds <= 0:
        return 0
    return min(rounds, max(1, int(math.ceil(11.0 * float(rounds) / 15.0))))


def count_paired_wins(cand_us: Sequence[float], inc_us: Sequence[float]) -> int:
    n = min(len(cand_us), len(inc_us))
    return sum(1 for r in range(n) if cand_us[r] > 0.0 and inc_us[r] > 0.0 and cand_us[r] < inc_us[r])


def beats_significantly(
    cand_us: Sequence[float],
    cand_stats: dict[str, float],
    inc_us: Sequence[float],
    inc_stats: dict[str, float],
    *,
    epsilon_us: float = DEFAULT_EPSILON_US,
    hysteresis_pct: float = DEFAULT_HYSTERESIS_PCT,
) -> bool:
    """Return True iff `cand` beats `inc` beyond paired-difference noise floor and paired win gate."""
    diffs: list[float] = []
    wins = 0
    for c, i in zip(cand_us, inc_us):
        if c > 0.0 and i > 0.0:
            d = float(i) - float(c)
            diffs.append(d)
            if d > 0.0:
                wins += 1
    if not diffs or cand_stats["median_us"] <= 0.0 or inc_stats["median_us"] <= 0.0:
        return False
    diffs.sort()
    paired_med_us = _percentile(diffs, 0.50)
    paired_iqr_us = max(0.0, _percentile(diffs, 0.75) - _percentile(diffs, 0.25))
    req_wins = min_paired_wins_for_rounds(len(diffs))
    rel_floor_us = (hysteresis_pct / 100.0) * inc_stats["median_us"]
    se_scale = math.sqrt(15.0 / max(15.0, float(len(diffs))))
    iqr_floor_us = 1.5 * paired_iqr_us * se_scale
    noise_floor_us = max(epsilon_us, rel_floor_us, iqr_floor_us)
    return (paired_med_us > noise_floor_us) and (wins >= req_wins)


def select_deterministic_winner(
    candidates: Sequence[dict[str, Any]],
    *,
    default_cfg: dict[str, Any] | None = None,
    epsilon_us: float = DEFAULT_EPSILON_US,
    hysteresis_pct: float = DEFAULT_HYSTERESIS_PCT,
) -> dict[str, Any]:
    """Permutation-invariant winner selection mirroring `metal/tune_metal.mm` exactly.

    Each item in `candidates` is `{"cfg": {...}, "round_us": [float, ...]}`.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    stats = [compute_sample_stats(c["round_us"]) for c in candidates]
    def_idx: int | None = None
    if default_cfg is not None:
        def_key = canonical_cfg_key(default_cfg)
        for i, c in enumerate(candidates):
            if canonical_cfg_key(c["cfg"]) == def_key:
                def_idx = i
                break

    def faster_key(idx: int) -> tuple[float, tuple[int, ...]]:
        return (stats[idx]["median_us"], canonical_cfg_key(candidates[idx]["cfg"]))

    def _is_faster(a: int, b: int) -> bool:
        if abs(stats[a]["median_us"] - stats[b]["median_us"]) > 1e-12:
            return stats[a]["median_us"] < stats[b]["median_us"]
        return canonical_cfg_key(candidates[a]["cfg"]) < canonical_cfg_key(candidates[b]["cfg"])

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
    win_idx = min(equiv, key=lambda idx: canonical_cfg_key(candidates[idx]["cfg"]))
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


def compare_stability_runs(run_docs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check 100% identical winning `cfg` across N independent tuning documents."""
    n_runs = len(run_docs)
    if n_runs == 0:
        return {"stability_verified": False, "stability_runs": 0, "mismatches": []}

    per_run_maps: list[dict[tuple[str, str, int], dict[str, Any]]] = []
    all_keys: set[tuple[str, str, int]] = set()
    for doc in run_docs:
        rmap: dict[tuple[str, str, int], dict[str, Any]] = {}
        for ent in doc.get("entries") or []:
            key = (str(ent["shape"]), str(ent["op"]), int(ent["batch"]))
            rmap[key] = dict(ent["cfg"])
            all_keys.add(key)
        per_run_maps.append(rmap)

    mismatches: list[dict[str, Any]] = []
    for key in sorted(all_keys):
        cfgs = [rmap.get(key) for rmap in per_run_maps]
        first = cfgs[0]
        if any(c != first for c in cfgs[1:]):
            mismatches.append(
                {
                    "shape": key[0],
                    "op": key[1],
                    "batch": key[2],
                    "cfgs_by_run": cfgs,
                }
            )

    return {
        "stability_verified": (n_runs >= 2 and len(mismatches) == 0),
        "stability_runs": n_runs,
        "mismatches": mismatches,
    }


def _is_nonneg_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0


def validate_tuning_schema(doc: dict[str, Any]) -> list[str]:
    """Validate a `hybridafd.tuning.v1` JSON document (Metal or CUDA); return error strings."""
    errors: list[str] = []
    if doc.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema must be {SCHEMA_VERSION!r}, got {doc.get('schema')!r}")
    for key in ("chip", "chip_slug", "quant", "memcpy_floor_gbps", "shapes", "entries"):
        if key not in doc:
            errors.append(f"missing required top-level key: {key}")
    if (
        not isinstance(doc.get("memcpy_floor_gbps"), (int, float))
        or isinstance(doc.get("memcpy_floor_gbps"), bool)
        or not math.isfinite(doc["memcpy_floor_gbps"])
        or doc["memcpy_floor_gbps"] <= 0
    ):
        errors.append("memcpy_floor_gbps must be a positive number")

    if "stability_verified" in doc and not isinstance(doc["stability_verified"], bool):
        errors.append("stability_verified must be a boolean")
    if "stability_runs" in doc and (
        not isinstance(doc["stability_runs"], int)
        or isinstance(doc["stability_runs"], bool)
        or doc["stability_runs"] < 1
    ):
        errors.append("stability_runs must be a positive integer")

    if "provenance" in doc:
        prov = doc["provenance"]
        if not isinstance(prov, dict):
            errors.append("provenance must be an object")
        else:
            if "shader_sha256" in prov:
                sha = prov["shader_sha256"]
                if not isinstance(sha, str) or not HEX64_RE.match(sha):
                    errors.append("provenance.shader_sha256 must be a 64-character lowercase hex digest")
            if "warmup_cv_pct" in prov and not _is_nonneg_finite_num(prov["warmup_cv_pct"]):
                errors.append("provenance.warmup_cv_pct must be a non-negative finite number")
            if "interleaved_rounds" in prov and (
                not isinstance(prov["interleaved_rounds"], int)
                or isinstance(prov["interleaved_rounds"], bool)
                or prov["interleaved_rounds"] < 1
            ):
                errors.append("provenance.interleaved_rounds must be a positive integer")
            if "hysteresis_pct" in prov and not _is_nonneg_finite_num(prov["hysteresis_pct"]):
                errors.append("provenance.hysteresis_pct must be a non-negative finite number")
            if "align_offset" in prov and (
                isinstance(prov["align_offset"], bool) or prov["align_offset"] not in (0, 8)
            ):
                errors.append("provenance.align_offset must be 0 or 8")
            if "stability_verified" in prov and not isinstance(prov["stability_verified"], bool):
                errors.append("provenance.stability_verified must be a boolean")
            if "stability_runs" in prov and (
                not isinstance(prov["stability_runs"], int)
                or isinstance(prov["stability_runs"], bool)
                or prov["stability_runs"] < 1
            ):
                errors.append("provenance.stability_runs must be a positive integer")

    shapes = doc.get("shapes")
    if not isinstance(shapes, dict) or not shapes:
        errors.append("shapes must be a non-empty object")
    entries = doc.get("entries")
    if not isinstance(entries, list) or not entries:
        errors.append("entries must be a non-empty list")
    else:
        for idx, ent in enumerate(entries):
            if not isinstance(ent, dict):
                errors.append(f"entries[{idx}] must be an object")
                continue
            for ek in ("shape", "op", "batch", "cfg", "parity_ok", "exact_bf16_pct", "max_ulp"):
                if ek not in ent:
                    errors.append(f"entries[{idx}] missing key {ek}")
            if ent.get("parity_ok") is not True or ent.get("max_ulp") != 0:
                errors.append(f"entries[{idx}] failed bit-exact parity gate")
            cfg = ent.get("cfg")
            if not isinstance(cfg, dict):
                errors.append(f"entries[{idx}].cfg must be an object")
            else:
                is_cuda_cfg = any(k in cfg for k in ("nw", "mt", "sk"))
                req_keys = ("nw", "mt", "sk") if is_cuda_cfg else ("sg_per_tg", "rps", "k_unroll", "stage_x")
                for ck in req_keys:
                    if not isinstance(cfg.get(ck), int) or isinstance(cfg.get(ck), bool):
                        errors.append(f"entries[{idx}].cfg.{ck} must be an integer")
            if "stats" in ent:
                st = ent["stats"]
                if not isinstance(st, dict):
                    errors.append(f"entries[{idx}].stats must be an object")
                else:
                    if not _is_nonneg_finite_num(st.get("iqr_us")):
                        errors.append(f"entries[{idx}].stats.iqr_us must be a non-negative finite number")
                    if not _is_nonneg_finite_num(st.get("cv_pct")):
                        errors.append(f"entries[{idx}].stats.cv_pct must be a non-negative finite number")
                    pw = st.get("paired_wins")
                    if not isinstance(pw, int) or isinstance(pw, bool) or pw < 0:
                        errors.append(f"entries[{idx}].stats.paired_wins must be a non-negative integer")
                    tbr = st.get("tie_break_reason")
                    if not isinstance(tbr, str) or not tbr.strip():
                        errors.append(f"entries[{idx}].stats.tie_break_reason must be a non-empty string")
    return errors


def build_tuning_document(
    *,
    chip: str,
    chip_slug: str,
    quant: str = "affine4",
    tune_reports: dict[str, dict[str, Any]],
    zero_overhead_reports: dict[str, dict[str, Any]] | None = None,
    shader_path: Path | None = None,
    stability_runs: int | None = None,
    stability_verified: bool | None = None,
) -> dict[str, Any]:
    """Assemble the canonical `hybridafd.tuning.v1` document from driver tune outputs."""
    qspec = resolve_quant_spec(quant)
    memcpy_samples = [
        float(rep["memcpy_floor_gbps"])
        for rep in tune_reports.values()
        if isinstance(rep.get("memcpy_floor_gbps"), (int, float)) and rep["memcpy_floor_gbps"] > 0
    ]
    memcpy_floor_gbps = round(max(memcpy_samples), 4) if memcpy_samples else 0.0

    shapes_obj: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    warmup_cvs: list[float] = []
    prov_sample: dict[str, Any] = {}

    for shape_name, rep in tune_reports.items():
        shapes_obj[shape_name] = {
            **(rep.get("shape_spec") or {}),
            "memcpy_floor_gbps": round(float(rep.get("memcpy_floor_gbps", 0.0)), 4),
            "gpu_footprint_mib": round(float(rep.get("gpu_footprint_mib", 0.0)), 2),
        }
        rep_prov = rep.get("provenance")
        if isinstance(rep_prov, dict):
            if not prov_sample:
                prov_sample = dict(rep_prov)
            wcv = rep_prov.get("warmup_cv_pct")
            if _is_nonneg_finite_num(wcv):
                warmup_cvs.append(float(wcv))
        for row in rep.get("results") or []:
            cfg = row["tuned_cfg"]
            ent: dict[str, Any] = {
                "shape": shape_name,
                "op": row["op"],
                "batch": int(row["batch"]),
                "cfg": {
                    "sg_per_tg": int(cfg["sg_per_tg"]),
                    "rps": int(cfg["rps"]),
                    "k_unroll": int(cfg["k_unroll"]),
                    "stage_x": int(cfg["stage_x"]),
                },
                "baseline_us": round(float(row["baseline_us"]), 4),
                "tuned_us": round(float(row["tuned_us"]), 4),
                "baseline_gbps": round(float(row["baseline_gbps"]), 2),
                "tuned_gbps": round(float(row["tuned_gbps"]), 2),
                "baseline_pct_memcpy": round(float(row["baseline_pct_memcpy"]), 2),
                "tuned_pct_memcpy": round(float(row["tuned_pct_memcpy"]), 2),
                "speedup_vs_baseline": round(float(row["speedup_vs_baseline"]), 4),
                "parity_ok": bool(row["parity_ok"]),
                "exact_bf16_pct": round(float(row["exact_bf16_pct"]), 4),
                "max_ulp": int(row["max_ulp"]),
                "mismatches": int(row["mismatches"]),
            }
            raw_stats = row.get("stats")
            if isinstance(raw_stats, dict):
                st_out: dict[str, Any] = {
                    "iqr_us": round(float(raw_stats.get("iqr_us", 0.0)), 4),
                    "cv_pct": round(float(raw_stats.get("cv_pct", 0.0)), 4),
                    "paired_wins": int(raw_stats.get("paired_wins", 0)),
                    "tie_break_reason": str(raw_stats.get("tie_break_reason", "clear_winner")),
                }
                if "paired_rounds" in raw_stats:
                    st_out["paired_rounds"] = int(raw_stats["paired_rounds"])
                if "guided_16_regret_us" in raw_stats:
                    st_out["guided_16_regret_us"] = round(float(raw_stats["guided_16_regret_us"]), 4)
                ent["stats"] = st_out
            raw_cands = row.get("candidates")
            if isinstance(raw_cands, list) and raw_cands:
                ent["candidates"] = [
                    {
                        "sg_per_tg": int(c["sg_per_tg"]),
                        "rps": int(c["rps"]),
                        "k_unroll": int(c["k_unroll"]),
                        "stage_x": int(c["stage_x"]),
                        "median_us": round(float(c["median_us"]), 4),
                        "stage2": bool(c.get("stage2", False)),
                        "guided_16": bool(c.get("guided_16", False)),
                    }
                    for c in raw_cands
                    if isinstance(c, dict)
                ]
            entries.append(ent)

    resolved_shader = shader_path if shader_path is not None else qspec["tier1"]
    shader_sha256: str | None = None
    if resolved_shader and Path(resolved_shader).is_file():
        shader_sha256 = compute_shader_sha256(Path(resolved_shader))
    elif isinstance(prov_sample.get("shader_sha256"), str) and HEX64_RE.match(prov_sample["shader_sha256"]):
        shader_sha256 = prov_sample["shader_sha256"]

    provenance: dict[str, Any] = {}
    if shader_sha256 is not None:
        provenance["shader_sha256"] = shader_sha256
    if warmup_cvs:
        provenance["warmup_cv_pct"] = round(max(warmup_cvs), 4)
    if "interleaved_rounds" in prov_sample:
        provenance["interleaved_rounds"] = int(prov_sample["interleaved_rounds"])
    if "hysteresis_pct" in prov_sample:
        provenance["hysteresis_pct"] = round(float(prov_sample["hysteresis_pct"]), 4)
    if "align_offset" in prov_sample:
        provenance["align_offset"] = int(prov_sample["align_offset"])
    if "deterministic" in prov_sample:
        provenance["deterministic"] = bool(prov_sample["deterministic"])
    if stability_runs is not None:
        provenance["stability_runs"] = int(stability_runs)
    if stability_verified is not None:
        provenance["stability_verified"] = bool(stability_verified)

    # Emit top-level metadata and `provenance` BEFORE `entries` so streaming
    # parsers (Zig tuning_loader.zig / C++) remain 100% unaffected.
    doc: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "live_tuned",
        "chip": chip,
        "chip_slug": chip_slug,
        "quant": qspec["tag"],
        "memcpy_floor_gbps": memcpy_floor_gbps,
        "shapes": shapes_obj,
    }
    if zero_overhead_reports:
        doc["zero_overhead_verified"] = all(
            bool(r.get("all_parity_ok")) for r in zero_overhead_reports.values()
        )
    if stability_runs is not None:
        doc["stability_runs"] = int(stability_runs)
    if stability_verified is not None:
        doc["stability_verified"] = bool(stability_verified)
    if provenance:
        doc["provenance"] = provenance
    doc["entries"] = entries
    return doc


def _run_driver_json(cmd: Sequence[str], run_fn: Any = subprocess.run) -> dict[str, Any]:
    proc = run_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"tune_metal failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout[:1000]}"
        )
    return json.loads(proc.stdout)


def _rel_or_abs(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def run_tune(
    *,
    quant: str = "all",
    shapes: Sequence[str] | None = None,
    batches: Sequence[int] = DEFAULT_BATCHES,
    out_path: Path | None = None,
    tuning_dir: Path = TUNING_DIR,
    verify_only: bool = False,
    replay_only: bool = False,
    restamp_shader_sha: bool = False,
    verify_controls: bool = False,
    skip_replay: bool = False,
    warmup: int = 3,
    iters: int = 11,
    rebuild: bool = False,
    deterministic: bool = True,
    guided: bool = False,
    stability_runs: int = 1,
    strict_stability: bool = False,
    align_offset: int = 0,
    interleaved_rounds: int = DEFAULT_INTERLEAVED_ROUNDS,
    hysteresis_pct: float = DEFAULT_HYSTERESIS_PCT,
    driver_bin: Path | None = None,
    run_fn: Any = subprocess.run,
) -> dict[str, Any]:
    """Run verification, autotuning, and/or replay across one or all Metal 4 quant families."""
    if align_offset not in (0, 8):
        raise ValueError(f"align_offset must be 0 or 8, got {align_offset!r}")
    if stability_runs < 1:
        raise ValueError(f"stability_runs must be >= 1, got {stability_runs!r}")
    if restamp_shader_sha and (verify_only or replay_only or verify_controls):
        raise ValueError("--restamp-shader-sha cannot be combined with --verify-only, --replay-only, or --verify-controls")
    if restamp_shader_sha and shapes:
        raise ValueError("--restamp-shader-sha cannot narrow --shapes (must verify all default shapes for the quant)")
    effective_stability_runs = max(int(stability_runs), 2) if strict_stability else int(stability_runs)

    chip, chip_slug = detect_apple_chip(run_fn=run_fn)
    if verify_controls:
        drv = driver_bin or ensure_driver_built(force_rebuild=rebuild, run_fn=run_fn)
        ctrl_report = _run_driver_json([str(drv), "--mode", "verify-controls"], run_fn=run_fn)
        ctrl_ok = (
            bool(ctrl_report.get("ok"))
            and bool(ctrl_report.get("all_positives_ok"))
            and bool(ctrl_report.get("all_specializations_ok"))
            and bool(ctrl_report.get("all_controls_caught"))
        )
        return {
            "ok": ctrl_ok,
            "chip": chip,
            "chip_slug": chip_slug,
            "mode": "verify-controls",
            "verify_controls": ctrl_report,
            "results": {},
        }
    batches_str = ",".join(str(int(b)) for b in batches)

    if quant == "all":
        quants = available_quant_families()
        if not quants:
            raise FileNotFoundError(
                "No complete Metal 4 quant shader pairs (baseline + tier1) were found in metal/kernels/."
            )
    else:
        q_resolved = resolve_quant_spec(quant)
        missing_shaders = [
            str(_rel_or_abs(p))
            for p in (q_resolved["baseline"], q_resolved["tier1"])
            if not p.is_file()
        ]
        if missing_shaders:
            avail = available_quant_families()
            raise FileNotFoundError(
                f"Quant family {q_resolved['name']!r} is missing shader file(s): {', '.join(missing_shaders)} "
                f"(available in this checkout: {', '.join(avail) if avail else 'none'})."
            )
        quants = [q_resolved["name"]]
    if out_path is not None and len(quants) > 1:
        raise ValueError("--out can only be used with a single --quant (not --quant all)")

    if replay_only or restamp_shader_sha:
        for qname in quants:
            q_out = out_path if out_path is not None else (tuning_dir / f"{chip_slug}_{qname}.json")
            if not q_out.is_file():
                raise FileNotFoundError(f"Tuning table not found for replay: {q_out}")
            try:
                replay_doc = json.loads(q_out.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Invalid tuning JSON {q_out}: {exc}") from exc
            if not isinstance(replay_doc, dict) or replay_doc.get("schema") != SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported or missing schema in {q_out}: "
                    f"expected {SCHEMA_VERSION!r}, got {replay_doc.get('schema') if isinstance(replay_doc, dict) else None!r}"
                )
            if restamp_shader_sha and replay_doc.get("chip_slug") != chip_slug:
                raise ValueError(
                    f"Cannot restamp {q_out}: table chip_slug={replay_doc.get('chip_slug')!r} "
                    f"does not match local chip_slug={chip_slug!r}"
                )

    drv = driver_bin or ensure_driver_built(force_rebuild=rebuild, run_fn=run_fn)

    per_quant: dict[str, dict[str, Any]] = {}
    all_ok = True

    for qname in quants:
        qspec = resolve_quant_spec(qname)
        qshapes = list(shapes) if shapes else list(qspec["shapes"])
        vshapes = list(shapes) if shapes else list(qspec.get("verify_shapes") or qspec["shapes"])
        baseline = qspec["baseline"]
        tier1 = qspec["tier1"]
        q_out = out_path if out_path is not None else (tuning_dir / f"{chip_slug}_{qname}.json")

        if replay_only or restamp_shader_sha:
            if not q_out.is_file():
                raise FileNotFoundError(f"Tuning table not found for replay: {q_out}")
            replay_cmd = [
                str(drv),
                "--quant",
                qname,
                "--mode",
                "replay-tuning",
                "--baseline",
                str(baseline),
                "--tier1",
                str(tier1),
                "--tuning",
                str(q_out),
                "--warmup",
                str(warmup),
                "--iters",
                str(iters),
            ]
            if align_offset:
                replay_cmd.extend(["--align-offset", str(align_offset)])
            replay_report = _run_driver_json(replay_cmd, run_fn=run_fn)
            replay_report["tuning_file"] = _rel_or_abs(q_out)
            replayed_entries = replay_report.get("replayed") or []
            replay_zero_ulp = (
                bool(replay_report.get("all_parity_ok"))
                and bool(replayed_entries)
                and all(
                    bool(r.get("parity_ok")) and int(r.get("max_ulp", 1)) == 0
                    for r in replayed_entries
                )
            )
            if restamp_shader_sha:
                zero_reports: dict[str, dict[str, Any]] = {}
                for sh in vshapes:
                    zcmd = [
                        str(drv),
                        "--quant",
                        qname,
                        "--mode",
                        "verify-zero-overhead",
                        "--baseline",
                        str(baseline),
                        "--tier1",
                        str(tier1),
                        "--shape",
                        sh,
                        "--batches",
                        batches_str,
                        "--warmup",
                        str(warmup),
                        "--iters",
                        str(iters),
                    ]
                    if align_offset:
                        zcmd.extend(["--align-offset", str(align_offset)])
                    zero_reports[sh] = _run_driver_json(zcmd, run_fn=run_fn)
                zero_ok = bool(zero_reports) and all(
                    bool(r.get("all_parity_ok"))
                    and bool(r.get("results"))
                    and all(
                        bool(row.get("parity_ok")) and int(row.get("max_ulp", 1)) == 0
                        for row in (r.get("results") or [])
                    )
                    for r in zero_reports.values()
                )
                q_ok = replay_zero_ulp and zero_ok
                new_sha = compute_shader_sha256(tier1)
                doc = json.loads(q_out.read_text(encoding="utf-8"))
                prov = doc.get("provenance")
                if not isinstance(prov, dict):
                    prov = {}
                    doc["provenance"] = prov
                old_sha = prov.get("shader_sha256")
                restamped = False
                if q_ok:
                    if isinstance(old_sha, str) and HEX64_RE.match(old_sha) and old_sha != new_sha:
                        prov["restamped_from_shader_sha256"] = old_sha
                    prov["shader_sha256"] = new_sha
                    schema_errors = validate_tuning_schema(doc)
                    if schema_errors:
                        raise RuntimeError(
                            f"Restamped {qname} tuning JSON failed schema check: {schema_errors}"
                        )
                    q_out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
                    restamped = True
                else:
                    all_ok = False
                per_quant[qname] = {
                    "ok": q_ok,
                    "quant": qspec["tag"],
                    "mode": "restamp-shader-sha",
                    "tuning_file": _rel_or_abs(q_out),
                    "restamped": restamped,
                    "old_shader_sha256": old_sha,
                    "new_shader_sha256": new_sha,
                    "zero_overhead": zero_reports,
                    "replay": replay_report,
                }
                continue

            q_ok = bool(replay_report.get("all_parity_ok"))
            if not q_ok:
                all_ok = False
            per_quant[qname] = {
                "ok": q_ok,
                "quant": qspec["tag"],
                "mode": "replay-only",
                "tuning_file": _rel_or_abs(q_out),
                "replay": replay_report,
            }
            continue

        zero_reports: dict[str, dict[str, Any]] = {}
        for sh in vshapes:
            zcmd = [
                str(drv),
                "--quant",
                qname,
                "--mode",
                "verify-zero-overhead",
                "--baseline",
                str(baseline),
                "--tier1",
                str(tier1),
                "--shape",
                sh,
                "--batches",
                batches_str,
                "--warmup",
                str(warmup),
                "--iters",
                str(iters),
            ]
            if align_offset:
                zcmd.extend(["--align-offset", str(align_offset)])
            zero_reports[sh] = _run_driver_json(zcmd, run_fn=run_fn)

        if verify_only:
            q_ok = all(bool(r.get("all_parity_ok")) for r in zero_reports.values())
            if not q_ok:
                all_ok = False
            per_quant[qname] = {
                "ok": q_ok,
                "quant": qspec["tag"],
                "mode": "verify-only",
                "zero_overhead": zero_reports,
            }
            continue

        pass_docs: list[dict[str, Any]] = []
        last_tune_reports: dict[str, dict[str, Any]] = {}
        for _pass_idx in range(effective_stability_runs):
            tune_reports: dict[str, dict[str, Any]] = {}
            for sh in qshapes:
                tcmd = [
                    str(drv),
                    "--quant",
                    qname,
                    "--mode",
                    "tune",
                    "--baseline",
                    str(baseline),
                    "--tier1",
                    str(tier1),
                    "--shape",
                    sh,
                    "--batches",
                    batches_str,
                    "--warmup",
                    str(warmup),
                    "--iters",
                    str(iters),
                    "--deterministic" if deterministic else "--no-deterministic",
                    "--guided" if guided else "--exhaustive",
                    "--rounds",
                    str(interleaved_rounds),
                    "--hysteresis-pct",
                    str(hysteresis_pct),
                    "--align-offset",
                    str(align_offset),
                ]
                tune_reports[sh] = _run_driver_json(tcmd, run_fn=run_fn)
            last_tune_reports = tune_reports
            pass_docs.append(
                build_tuning_document(
                    chip=chip,
                    chip_slug=chip_slug,
                    quant=qname,
                    tune_reports=tune_reports,
                    zero_overhead_reports=zero_reports,
                )
            )

        stability_info = compare_stability_runs(pass_docs)
        stability_ok = True if effective_stability_runs == 1 else bool(stability_info["stability_verified"])
        stability_verified: bool | None = (
            bool(stability_info["stability_verified"]) if effective_stability_runs >= 2 else None
        )
        recorded_runs: int | None = effective_stability_runs if effective_stability_runs >= 2 else None

        tuning_doc = build_tuning_document(
            chip=chip,
            chip_slug=chip_slug,
            quant=qname,
            tune_reports=last_tune_reports,
            zero_overhead_reports=zero_reports,
            stability_runs=recorded_runs,
            stability_verified=stability_verified,
        )
        schema_errors = validate_tuning_schema(tuning_doc)
        if schema_errors:
            raise RuntimeError(f"Generated {qname} tuning JSON failed schema check: {schema_errors}")

        wrote_table = False
        if not (strict_stability and not stability_ok):
            q_out.parent.mkdir(parents=True, exist_ok=True)
            q_out.write_text(json.dumps(tuning_doc, indent=2) + "\n", encoding="utf-8")
            wrote_table = True

        replay_report: dict[str, Any] | None = None
        if not skip_replay and wrote_table:
            rcmd = [
                str(drv),
                "--quant",
                qname,
                "--mode",
                "replay-tuning",
                "--baseline",
                str(baseline),
                "--tier1",
                str(tier1),
                "--tuning",
                str(q_out),
                "--warmup",
                str(warmup),
                "--iters",
                str(iters),
            ]
            if align_offset:
                rcmd.extend(["--align-offset", str(align_offset)])
            replay_report = _run_driver_json(rcmd, run_fn=run_fn)
            replay_report["tuning_file"] = _rel_or_abs(q_out)

        q_ok = (
            bool(tuning_doc.get("zero_overhead_verified", True))
            and stability_ok
            and (replay_report is None or bool(replay_report.get("all_parity_ok")))
        )
        if not q_ok:
            all_ok = False

        per_quant[qname] = {
            "ok": q_ok,
            "quant": qspec["tag"],
            "mode": "tune",
            "wrote_table": wrote_table,
            "entries": len(tuning_doc["entries"]),
            "memcpy_floor_gbps": tuning_doc["memcpy_floor_gbps"],
            "deterministic": deterministic,
            "stability_runs": effective_stability_runs,
            "stability_verified": bool(stability_info["stability_verified"]),
            "stability_mismatches": stability_info["mismatches"],
            "provenance": tuning_doc.get("provenance"),
            "zero_overhead": zero_reports,
            "tune": last_tune_reports,
            "replay": replay_report,
        }
        if wrote_table:
            per_quant[qname]["tuning_file"] = _rel_or_abs(q_out)
        else:
            per_quant[qname]["target_tuning_file"] = _rel_or_abs(q_out)

    return {
        "ok": all_ok,
        "chip": chip,
        "chip_slug": chip_slug,
        "quants": quants,
        "verify_only": verify_only,
        "replay_only": replay_only,
        "restamp_shader_sha": restamp_shader_sha,
        "deterministic": deterministic,
        "stability_runs": effective_stability_runs,
        "strict_stability": strict_stability,
        "align_offset": align_offset,
        "results": per_quant,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HybridAFD Metal 4 Autotuning verification, sweep, and replay."
    )
    parser.add_argument(
        "--quant",
        choices=(*QUANT_FAMILIES, "all"),
        default="mxfp4",
        help="Quantization family to tune (default: mxfp4; pass 'all' for all available families).",
    )
    parser.add_argument(
        "--shapes",
        default="",
        help="Comma-separated model shapes to tune (default: auto per quant family).",
    )
    parser.add_argument(
        "--batches",
        default=",".join(str(b) for b in DEFAULT_BATCHES),
        help="Comma-separated batch buckets (default: 1,2,4,8,16).",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Output path for single-quant tuning JSON (default: tuning/<chip_slug>_<quant>.json).",
    )
    parser.add_argument(
        "--summary-out",
        default="",
        help="Optional path to save full run summary JSON.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only run verify-zero-overhead parity checks.")
    parser.add_argument("--replay-only", action="store_true", help="Only replay existing tuning table(s).")
    parser.add_argument(
        "--restamp-shader-sha",
        action="store_true",
        help="Verify 0-ULP replay + zero-overhead parity on local chip and update provenance.shader_sha256.",
    )
    parser.add_argument(
        "--verify-controls",
        action="store_true",
        help="Run lab positive controls, negative-control falsification, and specialization parity matrix.",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per config.")
    parser.add_argument("--iters", type=int, default=11, help="Timed iterations per config.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of metal/tune_metal.mm.")
    parser.add_argument("--skip-replay", action="store_true", help="Skip replay-tuning check.")
    parser.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        default=True,
        help="Enable deterministic ABBA tournament, hysteresis, and canonical tie-breaking (default: on).",
    )
    parser.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="Disable two-stage deterministic tournament and run legacy single-stage sweep.",
    )
    parser.add_argument(
        "--guided",
        dest="guided",
        action="store_true",
        default=False,
        help="Use 16-point (sg x rps, k_unroll=1, stage_x=0) guided Metal sweep grid.",
    )
    parser.add_argument(
        "--exhaustive",
        dest="guided",
        action="store_false",
        help="Use exhaustive Metal sweep grid (default).",
    )
    parser.add_argument(
        "--stability-runs",
        type=int,
        default=1,
        help="Number of independent tune passes to verify 100%% identical winning configs (default: 1).",
    )
    parser.add_argument(
        "--strict-stability",
        action="store_true",
        help="Require >= 2 stability passes with 100%% identical winners; refuse to overwrite table on mismatch.",
    )
    parser.add_argument(
        "--align-offset",
        type=int,
        choices=(0, 8),
        default=0,
        help="Pointer-table FP4 weight byte offset (0 or 8 for safetensors mod16==8).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_INTERLEAVED_ROUNDS,
        help="Stage-2 interleaved ABBA paired rounds (default: 15).",
    )
    parser.add_argument(
        "--hysteresis-pct",
        type=float,
        default=DEFAULT_HYSTERESIS_PCT,
        help="Noise-floor relative hysteresis percentage (default: 1.5).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()] if args.shapes else None
    batches = [int(b.strip()) for b in args.batches.split(",") if b.strip()]
    out_path = Path(args.out) if args.out else None

    try:
        summary = run_tune(
            quant=args.quant,
            shapes=shapes,
            batches=batches,
            out_path=out_path,
            verify_only=args.verify_only,
            replay_only=args.replay_only,
            restamp_shader_sha=args.restamp_shader_sha,
            verify_controls=args.verify_controls,
            skip_replay=args.skip_replay,
            warmup=args.warmup,
            iters=args.iters,
            rebuild=args.rebuild,
            deterministic=args.deterministic,
            guided=args.guided,
            stability_runs=args.stability_runs,
            strict_stability=args.strict_stability,
            align_offset=args.align_offset,
            interleaved_rounds=args.rounds,
            hysteresis_pct=args.hysteresis_pct,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"HybridAFD Metal 4 Autotuning on {summary['chip']} ({summary['chip_slug']}):")
        for qname, res in summary["results"].items():
            line = f"  [{qname:7s}] ok={res['ok']} mode={res['mode']}"
            if "memcpy_floor_gbps" in res:
                line += f" memcpy={res['memcpy_floor_gbps']:.1f} GB/s"
            if res.get("stability_runs", 1) > 1:
                line += f" stability={res.get('stability_verified')} ({res['stability_runs']}x)"
            if "tuning_file" in res:
                line += f" table={res['tuning_file']}"
            rep = res.get("replay")
            if isinstance(rep, dict):
                line += f" replay_pso={rep.get('winning_pso_wall_ms', 0.0):.2f}ms"
            print(line)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
