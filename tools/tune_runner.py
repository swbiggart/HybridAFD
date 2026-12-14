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
import selectors
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from collections.abc import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if _FABRICTUNE_SRC.is_dir() and str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))
from cli.schemas import TUNING_SCHEMA, TUNING_SWEEP_LOG_SCHEMA  # noqa: E402
from fabrictune.hw_probe import detect_apple_gpu_cores  # noqa: E402
from fabrictune.tournament import (  # noqa: E402
    DEFAULT_EPSILON_US as DEFAULT_EPSILON_US,
    DEFAULT_HYSTERESIS_PCT,
    beats_significantly as beats_significantly,
    canonical_cfg_key as canonical_cfg_key,
    compare_stability_runs as _fabrictune_compare_stability_runs,
    compute_sample_stats as _fabrictune_compute_sample_stats,
    count_paired_wins as count_paired_wins,
    min_paired_wins_for_rounds as min_paired_wins_for_rounds,
    select_deterministic_winner,
)

DRIVER_SRC = REPO_ROOT / "metal" / "tune_metal.mm"
DRIVER_BIN = REPO_ROOT / ".build" / "bin" / "hybridafd-tune-metal"
TUNING_DIR = REPO_ROOT / "tuning"

SCHEMA_VERSION = TUNING_SCHEMA
QUANT_FAMILIES: tuple[str, ...] = ("affine4", "affine8", "mxfp4", "nvfp4", "mxfp8", "fp8", "bf16")
DEFAULT_SHAPES = ("moe_d4096_i1024_g64", "moe_d3072_i1536_g64")
DEFAULT_BATCHES = (1, 2, 4, 8, 16)
DEFAULT_INTERLEAVED_ROUNDS = 15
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
        "shapes": ("dsv41", "ergo"),
        "verify_shapes": ("dsv41", "mxfp4_ptrs_swiglu", "mxfp4_ptrs_clamped", "mxfp4_ptrs_oai", "mxfp4_ptrs_relu2"),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "mxfp4_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "mxfp4_moe.metal",
    },
    "nvfp4": {
        "tag": "nvfp4_g16",
        "shapes": ("minimax_m3", "nemotron3_super", "moe_d2304_i1152_softcap", "inkling2_small"),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "nvfp4_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "nvfp4_moe.metal",
    },
    "mxfp8": {
        "tag": "mxfp8_g32",
        "shapes": ("inkling2_mxfp8", "inkling2_small_mxfp8"),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "mxfp8_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "mxfp8_moe.metal",
    },
    "fp8": {
        "tag": "fp8_b128",
        "shapes": ("qwen4_35b",),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "fp8_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "fp8_moe.metal",
    },
    "bf16": {
        "tag": "bf16",
        "shapes": ("qwen4_35b",),
        "baseline": REPO_ROOT / "metal" / "kernels" / "baselines" / "bf16_baseline.metal",
        "tier1": REPO_ROOT / "metal" / "kernels" / "bf16_moe.metal",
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
        "mxfp8": "mxfp8",
        "mxfp8_g32": "mxfp8",
        "fp8": "fp8",
        "fp8b128": "fp8",
        "fp8_b128": "fp8",
        "bf16": "bf16",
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


def detect_host_gpu_cores(run_fn: Any = subprocess.run) -> int | None:
    """Return Apple Silicon GPU core count via `fabrictune.hw_probe.detect_apple_gpu_cores`."""
    try:
        _, cores = detect_apple_gpu_cores(run_fn=run_fn)
        return int(cores) if isinstance(cores, int) and cores > 0 else None
    except Exception:
        return None


def resolve_tuning_table_path(
    tuning_dir: Path,
    chip_slug: str,
    quant_name: str,
    *,
    gpu_cores: int | None = None,
    for_write: bool = False,
    core_keyed: bool = False,
) -> Path:
    """Resolve `tuning/{chip_slug}_{gpu_cores}c_{quant}.json` FIRST, falling back to `{chip_slug}_{quant}.json`."""
    core_path = tuning_dir / f"{chip_slug}_{gpu_cores}c_{quant_name}.json" if gpu_cores else None
    legacy_path = tuning_dir / f"{chip_slug}_{quant_name}.json"
    if for_write:
        if core_keyed and core_path is not None:
            return core_path
        if core_path is not None and core_path.is_file():
            return core_path
        return legacy_path
    if core_path is not None and core_path.is_file():
        return core_path
    return legacy_path


def verify_table_gpu_cores(doc: dict[str, Any], host_gpu_cores: int | None, path: Path) -> None:
    """Fail closed if a loaded tuning table's optional `gpu_cores` field disagrees with host GPU cores."""
    if host_gpu_cores is None or host_gpu_cores <= 0:
        return
    table_cores = doc.get("gpu_cores")
    if table_cores is not None:
        if not isinstance(table_cores, int) or isinstance(table_cores, bool) or table_cores != host_gpu_cores:
            raise ValueError(
                f"GPU core count mismatch in {path}: table gpu_cores={table_cores!r} "
                f"disagrees with host gpu_cores={host_gpu_cores}"
            )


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
    ver_file = REPO_ROOT / "VERSION"
    ver_str = ver_file.read_text(encoding="utf-8").strip() if ver_file.is_file() else "0.0.0-dev"
    cmd = [
        "/usr/bin/clang++",
        "-O3",
        "-std=c++17",
        "-fobjc-arc",
        f'-DHYBRIDAFD_VERSION="{ver_str}"',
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


def compute_sample_stats(samples_us: Sequence[float]) -> dict[str, float]:
    """Compute sample stats via `fabrictune.tournament` plus extended quantiles."""
    vals = sorted(float(v) for v in samples_us if isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0)
    base = _fabrictune_compute_sample_stats(vals)
    if not vals:
        return {**base, "min_us": 0.0, "p90_us": 0.0, "q1_us": 0.0, "q3_us": 0.0}

    def _pct(q: float) -> float:
        if len(vals) == 1:
            return vals[0]
        pos = q * (len(vals) - 1)
        lo = int(math.floor(pos))
        hi = min(len(vals) - 1, int(math.ceil(pos)))
        frac = pos - lo
        return vals[lo] * (1.0 - frac) + vals[hi] * frac

    return {
        **base,
        "min_us": vals[0],
        "p90_us": _pct(0.90),
        "q1_us": _pct(0.25),
        "q3_us": _pct(0.75),
    }


def select_stage2_winner(
    baseline_cfg: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    *,
    hysteresis_pct: float = DEFAULT_HYSTERESIS_PCT,
    min_paired_wins: int | None = None,
) -> dict[str, Any]:
    """Select the deterministic Stage-2 tournament winner via `fabrictune.tournament.select_deterministic_winner`."""
    return select_deterministic_winner(
        baseline_cfg,
        candidates,
        hysteresis_pct=hysteresis_pct,
        min_paired_wins=min_paired_wins,
    )


def compare_stability_runs(run_docs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check 100% identical winning `cfg` across N independent tuning documents via `fabrictune.tournament`."""
    res = _fabrictune_compare_stability_runs(run_docs)
    n_runs = int(res["stability_runs"])
    mismatches = [
        {
            "shape": m["shape_key"],
            "op": m["op"],
            "batch": m["batch"],
            "cfgs_by_run": m["cfgs"],
        }
        for m in res["mismatches"]
    ]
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

    if "gpu_cores" in doc and (
        not isinstance(doc["gpu_cores"], int)
        or isinstance(doc["gpu_cores"], bool)
        or doc["gpu_cores"] < 1
    ):
        errors.append("gpu_cores must be a positive integer")
    if "memcpy_floor_cv_pct" in doc and not _is_nonneg_finite_num(doc["memcpy_floor_cv_pct"]):
        errors.append("memcpy_floor_cv_pct must be a non-negative finite number")
    if "memcpy_floor_cb_ms" in doc and not _is_nonneg_finite_num(doc["memcpy_floor_cb_ms"]):
        errors.append("memcpy_floor_cb_ms must be a non-negative finite number")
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
            if "n_uniq" in ent and (
                not isinstance(ent["n_uniq"], int)
                or isinstance(ent["n_uniq"], bool)
                or ent["n_uniq"] < 1
            ):
                errors.append(f"entries[{idx}].n_uniq must be a positive integer")
            if "pairs" in ent and (
                not isinstance(ent["pairs"], int)
                or isinstance(ent["pairs"], bool)
                or ent["pairs"] < 1
            ):
                errors.append(f"entries[{idx}].pairs must be a positive integer")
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


def compact_tuning_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a `hybridafd.tuning.v1` document with verbose per-candidate sweep logs stripped."""
    cleaned = dict(doc)
    raw_entries = doc.get("entries")
    if isinstance(raw_entries, list):
        cleaned["entries"] = [
            ({k: v for k, v in ent.items() if k != "candidates"} if isinstance(ent, dict) else ent)
            for ent in raw_entries
        ]
    return cleaned


def format_compact_tuning_json(doc: dict[str, Any]) -> str:
    """Serialize a winner-only `hybridafd.tuning.v1` document in compact 1-line-per-entry JSON.

    Strips verbose `entries[].candidates` sweep logs so committed `tuning/*.json` files stay
    small and diff-friendly while preserving every winning entry, shape, provenance field, and
    `zero_overhead_verified` flag identically for all Zig/C++/Python loaders.
    """
    cleaned = compact_tuning_document(doc)
    lines = ["{"]
    items = list(cleaned.items())
    for idx, (k, v) in enumerate(items):
        comma = "," if idx + 1 < len(items) else ""
        if k == "entries" and isinstance(v, list):
            lines.append('"entries":[')
            for ei, ent in enumerate(v):
                ec = "," if ei + 1 < len(v) else ""
                lines.append(json.dumps(ent, separators=(",", ":")) + ec)
            lines.append("]" + comma)
        else:
            lines.append(f'{json.dumps(k)}:{json.dumps(v, separators=(",", ":"))}{comma}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _norm_path_for_compare(path: Path) -> Path:
    """Normalize path case for containment/equality comparisons on case-insensitive hosts."""
    s = os.path.normcase(str(path))
    if sys.platform == "darwin":
        s = s.lower()
    return Path(s)


def validate_sweep_log_path(
    sweep_log_path: Path | None,
    *,
    out_paths: Sequence[Path] = (),
    repo_root: Path = REPO_ROOT,
) -> Path | None:
    """Validate an optional `--sweep-log` path: must resolve outside git repo root and != any `--out` path."""
    if sweep_log_path is None:
        return None
    resolved_sweep = sweep_log_path.expanduser().resolve()
    resolved_root = repo_root.resolve()
    norm_sweep = _norm_path_for_compare(resolved_sweep)
    norm_root = _norm_path_for_compare(resolved_root)
    try:
        norm_sweep.relative_to(norm_root)
        inside_repo = True
    except ValueError:
        inside_repo = False
    if inside_repo:
        raise ValueError(
            f"--sweep-log path {sweep_log_path} resolves inside the git repository ({resolved_root}); "
            "sweep logs must be written outside git (e.g. /tmp or an external artifact directory)."
        )
    for op in out_paths:
        if norm_sweep == _norm_path_for_compare(op.expanduser().resolve()):
            raise ValueError(
                f"--sweep-log path {sweep_log_path} must not resolve equal to --out path {op}."
            )
    return resolved_sweep


def write_text_atomic(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to `path` via a same-directory temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def build_sweep_log_document(
    *,
    chip: str,
    chip_slug: str,
    quant: str,
    tune_reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble an optional external candidate sweep log artifact (`hybridafd.tuning_sweep_log.v1`)."""
    qspec = resolve_quant_spec(quant)
    shapes_log: dict[str, list[dict[str, Any]]] = {}
    for shape_name, rep in tune_reports.items():
        actual_shape = str(rep.get("shape") or shape_name)
        rows_out: list[dict[str, Any]] = []
        for row in rep.get("results") or []:
            if not isinstance(row, dict):
                continue
            rows_out.append(
                {
                    "op": row.get("op"),
                    "batch": row.get("batch"),
                    "tuned_cfg": row.get("tuned_cfg"),
                    "tuned_us": row.get("tuned_us"),
                    "stats": row.get("stats"),
                    "candidates": row.get("candidates") or [],
                }
            )
        shapes_log[actual_shape] = rows_out
    return {
        "schema": TUNING_SWEEP_LOG_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chip": chip,
        "chip_slug": chip_slug,
        "quant": qspec["tag"],
        "shapes": shapes_log,
    }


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
    gpu_cores: int | None = None,
) -> dict[str, Any]:
    """Assemble the canonical `hybridafd.tuning.v1` document from driver tune outputs."""
    qspec = resolve_quant_spec(quant)
    memcpy_samples = [
        float(rep["memcpy_floor_gbps"])
        for rep in tune_reports.values()
        if isinstance(rep.get("memcpy_floor_gbps"), (int, float)) and rep["memcpy_floor_gbps"] > 0
    ]
    memcpy_floor_gbps = round(max(memcpy_samples), 4) if memcpy_samples else 0.0
    cv_samples = [
        float(rep["memcpy_floor_cv_pct"])
        for rep in tune_reports.values()
        if _is_nonneg_finite_num(rep.get("memcpy_floor_cv_pct"))
    ]
    cb_ms_samples = [
        float(rep["memcpy_floor_cb_ms"])
        for rep in tune_reports.values()
        if isinstance(rep.get("memcpy_floor_cb_ms"), (int, float)) and not isinstance(rep.get("memcpy_floor_cb_ms"), bool) and rep["memcpy_floor_cb_ms"] > 0
    ]

    shapes_obj: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    warmup_cvs: list[float] = []
    prov_sample: dict[str, Any] = {}

    for shape_name, rep in tune_reports.items():
        actual_shape = str(rep.get("shape") or shape_name)
        shape_spec = dict(rep.get("shape_spec") or {})
        shape_topk = int(shape_spec.get("topk") or 0)
        shapes_obj[actual_shape] = {
            **shape_spec,
            "memcpy_floor_gbps": round(float(rep.get("memcpy_floor_gbps", 0.0)), 4),
            "gpu_footprint_mib": round(float(rep.get("gpu_footprint_mib", 0.0)), 2),
        }
        if _is_nonneg_finite_num(rep.get("memcpy_floor_cv_pct")):
            shapes_obj[actual_shape]["memcpy_floor_cv_pct"] = round(float(rep["memcpy_floor_cv_pct"]), 4)
        if _is_nonneg_finite_num(rep.get("memcpy_floor_cb_ms")) and float(rep.get("memcpy_floor_cb_ms", 0.0)) > 0:
            shapes_obj[actual_shape]["memcpy_floor_cb_ms"] = round(float(rep["memcpy_floor_cb_ms"]), 4)
        rep_prov = rep.get("provenance")
        if isinstance(rep_prov, dict):
            if not prov_sample:
                prov_sample = dict(rep_prov)
            wcv = rep_prov.get("warmup_cv_pct")
            if _is_nonneg_finite_num(wcv):
                warmup_cvs.append(float(wcv))
        for row in rep.get("results") or []:
            cfg = row["tuned_cfg"]
            b_val = int(row["batch"])
            ent: dict[str, Any] = {
                "shape": actual_shape,
                "op": row["op"],
                "batch": b_val,
            }
            if isinstance(row.get("n_uniq"), int) and not isinstance(row.get("n_uniq"), bool) and row["n_uniq"] > 0:
                ent["n_uniq"] = int(row["n_uniq"])
            if isinstance(row.get("pairs"), int) and not isinstance(row.get("pairs"), bool) and row["pairs"] > 0:
                ent["pairs"] = int(row["pairs"])
            elif shape_topk > 0:
                ent["pairs"] = b_val * shape_topk
            ent.update(
                {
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
            )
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
            # Winner-only compact tables never embed verbose `candidates[]` sweep logs
            # (write external sweep artifacts via `--sweep-log <path>` instead).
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
    }
    if isinstance(gpu_cores, int) and gpu_cores > 0:
        doc["gpu_cores"] = gpu_cores
    doc["quant"] = qspec["tag"]
    doc["memcpy_floor_gbps"] = memcpy_floor_gbps
    if cv_samples:
        doc["memcpy_floor_cv_pct"] = round(max(cv_samples), 4)
    if cb_ms_samples:
        doc["memcpy_floor_cb_ms"] = round(min(cb_ms_samples), 4)
    doc["shapes"] = shapes_obj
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


def _emit_jsonl_line(raw_line: str, on_event: Callable[[dict[str, Any]], None]) -> None:
    s = raw_line.strip()
    if not s.startswith("{"):
        return
    try:
        evt = json.loads(s)
    except ValueError:
        return
    if isinstance(evt, dict) and "event" in evt:
        on_event(evt)


def run_streaming_subprocess(
    cmd: Sequence[str],
    *,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    run_fn: Any = subprocess.run,
    add_progress_flag: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a tuner command, streaming stderr `--progress-jsonl` events live via Popen+selectors when `on_event` is set."""
    if on_event is None:
        return run_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    eff_cmd = list(cmd)
    added_progress = False
    if add_progress_flag and "--progress-jsonl" not in eff_cmd:
        eff_cmd.append("--progress-jsonl")
        added_progress = True
    if run_fn is not subprocess.run:
        proc = run_fn(eff_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if not (added_progress and proc.returncode == 2 and "Unknown argument: --progress-jsonl" in (proc.stderr or "")):
            for line in (proc.stderr or "").splitlines():
                _emit_jsonl_line(line, on_event)
            return proc
        return run_streaming_subprocess(
            [a for a in eff_cmd if a != "--progress-jsonl"],
            on_event=on_event,
            run_fn=run_fn,
            add_progress_flag=False,
        )
    proc_p = subprocess.Popen(eff_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False, bufsize=0)
    assert proc_p.stdout is not None and proc_p.stderr is not None
    sel = selectors.DefaultSelector()
    sel.register(proc_p.stdout, selectors.EVENT_READ, "stdout")
    sel.register(proc_p.stderr, selectors.EVENT_READ, "stderr")
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    err_buf = bytearray()
    try:
        while sel.get_map():
            for key, _ in sel.select():
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    sel.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                if key.data == "stdout":
                    out_chunks.append(chunk)
                else:
                    err_chunks.append(chunk)
                    err_buf.extend(chunk)
                    while True:
                        nl = err_buf.find(b"\n")
                        if nl < 0:
                            break
                        line_b = bytes(err_buf[:nl])
                        del err_buf[: nl + 1]
                        _emit_jsonl_line(line_b.decode("utf-8", errors="replace"), on_event)
        if err_buf:
            _emit_jsonl_line(bytes(err_buf).decode("utf-8", errors="replace"), on_event)
        rc = proc_p.wait()
    except BaseException:
        try:
            proc_p.kill()
            proc_p.wait(timeout=2.0)
        except Exception:
            pass
        raise
    finally:
        sel.close()
        for pipe in (proc_p.stdout, proc_p.stderr):
            try:
                if pipe is not None and not pipe.closed:
                    pipe.close()
            except Exception:
                pass
    proc = subprocess.CompletedProcess(
        eff_cmd,
        rc,
        b"".join(out_chunks).decode("utf-8", errors="replace"),
        b"".join(err_chunks).decode("utf-8", errors="replace"),
    )
    if added_progress and rc == 2 and "Unknown argument: --progress-jsonl" in proc.stderr:
        return run_streaming_subprocess(
            [a for a in eff_cmd if a != "--progress-jsonl"],
            on_event=on_event,
            run_fn=run_fn,
            add_progress_flag=False,
        )
    return proc


def _filter_non_progress_stderr(stderr_text: str) -> str:
    """Drop streaming `--progress-jsonl` event lines from stderr before formatting a RuntimeError."""
    kept: list[str] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"event"' in s:
            try:
                ev = json.loads(s)
                if isinstance(ev, dict) and isinstance(ev.get("event"), str):
                    continue
            except Exception:
                pass
        kept.append(ln)
    return "\n".join(kept)


def _run_driver_json(
    cmd: Sequence[str],
    run_fn: Any = subprocess.run,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    proc = run_streaming_subprocess(cmd, on_event=on_event, run_fn=run_fn)
    if proc.returncode != 0:
        clean_err = _filter_non_progress_stderr(proc.stderr)
        raise RuntimeError(
            f"tune_metal failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"stderr:\n{clean_err}\nstdout:\n{proc.stdout[:1000]}"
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
    config_path: str | Path | None = None,
    dims_spec: str | None = None,
    batches: Sequence[int] = DEFAULT_BATCHES,
    out_path: Path | None = None,
    sweep_log_path: Path | None = None,
    tuning_dir: Path = TUNING_DIR,
    core_keyed: bool = False,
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
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run verification, autotuning, and/or replay across one or all Metal 4 quant families."""
    if align_offset not in (0, 8):
        raise ValueError(f"align_offset must be 0 or 8, got {align_offset!r}")
    if stability_runs < 1:
        raise ValueError(f"stability_runs must be >= 1, got {stability_runs!r}")
    if restamp_shader_sha and (verify_only or replay_only or verify_controls):
        raise ValueError("--restamp-shader-sha cannot be combined with --verify-only, --replay-only, or --verify-controls")
    if restamp_shader_sha and (shapes or config_path or dims_spec):
        raise ValueError("--restamp-shader-sha cannot narrow --shapes/--config/--dims (must verify all default shapes for the quant)")
    effective_stability_runs = max(int(stability_runs), 2) if strict_stability else int(stability_runs)

    chip, chip_slug = detect_apple_chip(run_fn=run_fn)
    gpu_cores = detect_host_gpu_cores(run_fn=run_fn)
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
            "gpu_cores": gpu_cores,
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

    if sweep_log_path is not None:
        planned_out_paths = [
            out_path
            if out_path is not None
            else resolve_tuning_table_path(
                tuning_dir,
                chip_slug,
                qn,
                gpu_cores=gpu_cores,
                for_write=not (replay_only or restamp_shader_sha),
                core_keyed=core_keyed,
            )
            for qn in quants
        ]
        validate_sweep_log_path(sweep_log_path, out_paths=planned_out_paths)
        if len(quants) > 1:
            for qn in quants:
                q_sw = sweep_log_path.with_name(f"{sweep_log_path.stem}_{qn}{sweep_log_path.suffix or '.json'}")
                validate_sweep_log_path(q_sw, out_paths=planned_out_paths)

    if replay_only or restamp_shader_sha:
        for qname in quants:
            q_out = (
                out_path
                if out_path is not None
                else resolve_tuning_table_path(tuning_dir, chip_slug, qname, gpu_cores=gpu_cores, for_write=False)
            )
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
            verify_table_gpu_cores(replay_doc, gpu_cores, q_out)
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
        use_dynamic_selector = bool(config_path) or bool(dims_spec)
        qshapes = ["__dynamic__"] if use_dynamic_selector else (list(shapes) if shapes else list(qspec["shapes"]))
        vshapes = ["__dynamic__"] if use_dynamic_selector else (
            list(shapes) if shapes else list(qspec.get("verify_shapes") or qspec["shapes"])
        )
        baseline = qspec["baseline"]
        tier1 = qspec["tier1"]
        q_out = (
            out_path
            if out_path is not None
            else resolve_tuning_table_path(
                tuning_dir,
                chip_slug,
                qname,
                gpu_cores=gpu_cores,
                for_write=not (replay_only or restamp_shader_sha),
                core_keyed=core_keyed,
            )
        )

        def _shape_selector_flags(sh: str) -> list[str]:
            if sh == "__dynamic__":
                if config_path:
                    return ["--config", str(config_path)]
                if dims_spec:
                    return ["--dims", str(dims_spec)]
            return ["--shape", sh]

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
            replay_report = _run_driver_json(replay_cmd, run_fn=run_fn, on_event=on_event)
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
                    zero_reports[sh] = _run_driver_json(zcmd, run_fn=run_fn, on_event=on_event)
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
                    q_out.write_text(format_compact_tuning_json(doc), encoding="utf-8")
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
                *_shape_selector_flags(sh),
                "--batches",
                batches_str,
                "--warmup",
                str(warmup),
                "--iters",
                str(iters),
            ]
            if align_offset:
                zcmd.extend(["--align-offset", str(align_offset)])
            zrep = _run_driver_json(zcmd, run_fn=run_fn, on_event=on_event)
            zkey = str(zrep.get("shape") or sh) if sh == "__dynamic__" else sh
            zero_reports[zkey] = zrep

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
        sweep_log_written: str | None = None
        sweep_log_errors: list[str] = []
        for pass_idx in range(effective_stability_runs):
            tune_reports: dict[str, dict[str, Any]] = {}
            is_last_pass = pass_idx + 1 == effective_stability_runs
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
                    *_shape_selector_flags(sh),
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
                shape_sweep_tmp: Path | None = None
                if sweep_log_path is not None and is_last_pass:
                    shape_sweep_tmp = sweep_log_path.parent / f".{sweep_log_path.name}.{qname}.{sh}.tmp.{os.getpid()}"
                    shape_sweep_tmp.parent.mkdir(parents=True, exist_ok=True)
                    tcmd.extend(["--sweep-log", str(shape_sweep_tmp)])
                trep = _run_driver_json(tcmd, run_fn=run_fn, on_event=on_event)
                if shape_sweep_tmp is not None:
                    try:
                        if not shape_sweep_tmp.is_file():
                            sweep_log_errors.append(
                                f"--sweep-log requested for {qname}/{sh} but driver did not write {shape_sweep_tmp}"
                            )
                        else:
                            try:
                                sw_data = json.loads(shape_sweep_tmp.read_text(encoding="utf-8"))
                            except (OSError, json.JSONDecodeError) as exc:
                                sweep_log_errors.append(
                                    f"--sweep-log temp artifact {shape_sweep_tmp} is unreadable/malformed JSON: {exc}"
                                )
                                sw_data = None
                            if sw_data is not None:
                                if not isinstance(sw_data, dict) or not isinstance(sw_data.get("results"), list):
                                    sweep_log_errors.append(
                                        f"--sweep-log temp artifact {shape_sweep_tmp} missing 'results' list"
                                    )
                                else:
                                    by_key = {
                                        (r.get("op"), r.get("batch")): r.get("candidates")
                                        for r in sw_data["results"]
                                        if isinstance(r, dict) and isinstance(r.get("candidates"), list)
                                    }
                                    for row in trep.get("results") or []:
                                        if isinstance(row, dict):
                                            key = (row.get("op"), row.get("batch"))
                                            if key in by_key and not row.get("candidates"):
                                                row["candidates"] = by_key[key]
                    finally:
                        try:
                            if shape_sweep_tmp.exists():
                                shape_sweep_tmp.unlink()
                        except OSError:
                            pass
                tkey = str(trep.get("shape") or sh) if sh == "__dynamic__" else sh
                tune_reports[tkey] = trep
            last_tune_reports = tune_reports
            pass_docs.append(
                build_tuning_document(
                    chip=chip,
                    chip_slug=chip_slug,
                    quant=qname,
                    tune_reports=tune_reports,
                    zero_overhead_reports=zero_reports,
                    gpu_cores=gpu_cores,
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
            gpu_cores=gpu_cores,
        )
        schema_errors = validate_tuning_schema(tuning_doc)
        if schema_errors:
            raise RuntimeError(f"Generated {qname} tuning JSON failed schema check: {schema_errors}")

        # Always persist the winning tuning table atomically BEFORE handling optional sweep-log output
        # so sweep-log I/O or format failures never lose a valid tuned winner table.
        wrote_table = False
        if not (strict_stability and not stability_ok):
            write_text_atomic(q_out, format_compact_tuning_json(tuning_doc))
            wrote_table = True

        if sweep_log_path is not None:
            if sweep_log_errors:
                table_note = (
                    f"winning tuning table safely written to {q_out}"
                    if wrote_table
                    else f"winning tuning table write skipped due to strict stability failure ({q_out} unchanged)"
                )
                raise RuntimeError(
                    f"Sweep log capture failed ({table_note}): "
                    + "; ".join(sweep_log_errors)
                )
            q_sweep_out = (
                sweep_log_path
                if len(quants) == 1
                else sweep_log_path.with_name(f"{sweep_log_path.stem}_{qname}{sweep_log_path.suffix or '.json'}")
            )
            validate_sweep_log_path(q_sweep_out, out_paths=[q_out])
            sweep_doc = build_sweep_log_document(
                chip=chip,
                chip_slug=chip_slug,
                quant=qname,
                tune_reports=last_tune_reports,
            )
            write_text_atomic(q_sweep_out, json.dumps(sweep_doc, indent=2) + "\n")
            sweep_log_written = str(q_sweep_out)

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
            replay_report = _run_driver_json(rcmd, run_fn=run_fn, on_event=on_event)
            replay_report["tuning_file"] = _rel_or_abs(q_out)
            if on_event is not None:
                on_event({
                    "event": "replay_done",
                    "quant": qname,
                    "replay_ms": float(replay_report.get("winning_pso_wall_ms") or 0.0),
                    "digest": str((tuning_doc.get("provenance") or {}).get("shader_sha256") or "")[:12],
                    "all_parity_ok": bool(replay_report.get("all_parity_ok")),
                })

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
        if sweep_log_written is not None:
            per_quant[qname]["sweep_log"] = sweep_log_written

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
        "--config",
        default="",
        help="Optional Hugging Face config.json path for shape-agnostic tuning.",
    )
    parser.add_argument(
        "--dims",
        default="",
        help="Optional dynamic dimensions <H>:<I>:<topk>:<E>[:act_mode[:no_gate[:use_ptrs]]].",
    )
    parser.add_argument(
        "--core-keyed",
        action="store_true",
        help="Write core-count keyed filename tuning/<chip_slug>_<gpu_cores>c_<quant>.json.",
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
        "--sweep-log",
        default="",
        help="Optional external artifact path (outside git) to write full per-candidate sweep logs.",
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
    sweep_log_path = Path(args.sweep_log).expanduser() if args.sweep_log else None

    try:
        summary = run_tune(
            quant=args.quant,
            shapes=shapes,
            config_path=args.config or None,
            dims_spec=args.dims or None,
            batches=batches,
            out_path=out_path,
            sweep_log_path=sweep_log_path,
            core_keyed=args.core_keyed,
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
