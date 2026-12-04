# SPDX-License-Identifier: Apache-2.0
"""First-class `./hybridafd tune` CLI subcommand handler and human formatter."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from cli.errors import HybridAFDError
from tools.tune_runner import (
    DEFAULT_BATCHES,
    DEFAULT_HYSTERESIS_PCT,
    DEFAULT_INTERLEAVED_ROUNDS,
    QUANT_FAMILIES,
    run_tune,
)


def run_tune_cmd(
    args: Any,
    *,
    cwd: Path | None = None,
    run_fn: Any = subprocess.run,
) -> dict[str, Any]:
    """Execute `./hybridafd tune` using the shared pure-stdlib `tools.tune_runner` engine."""
    quant = str(getattr(args, "quant", "all") or "all")
    shape_raw = str(getattr(args, "shape", "auto") or "auto").strip()
    shapes = None if (not shape_raw or shape_raw == "auto") else [s.strip() for s in shape_raw.split(",") if s.strip()]

    batches_raw = str(getattr(args, "batches", "") or "").strip()
    try:
        batches = (
            [int(x.strip()) for x in batches_raw.split(",") if x.strip()]
            if batches_raw
            else list(DEFAULT_BATCHES)
        )
    except ValueError as exc:
        raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --batches value {batches_raw!r}: {exc}") from exc

    out_raw = getattr(args, "out", None)
    out_path = Path(out_raw) if out_raw else None
    tuning_dir = (Path(cwd) / "tuning") if cwd is not None else None

    kwargs: dict[str, Any] = {
        "quant": quant,
        "shapes": shapes,
        "batches": batches,
        "out_path": out_path,
        "verify_only": bool(getattr(args, "verify_only", False)),
        "replay_only": bool(getattr(args, "replay_only", False)),
        "skip_replay": bool(getattr(args, "skip_replay", False)),
        "warmup": int(getattr(args, "warmup", 3)),
        "iters": int(getattr(args, "iters", 11)),
        "rebuild": bool(getattr(args, "rebuild", False)),
        "deterministic": bool(getattr(args, "deterministic", True)),
        "guided": bool(getattr(args, "guided", False)),
        "stability_runs": int(getattr(args, "stability_runs", 1)),
        "strict_stability": bool(getattr(args, "strict_stability", False)),
        "align_offset": int(getattr(args, "align_offset", 0)),
        "interleaved_rounds": int(getattr(args, "rounds", DEFAULT_INTERLEAVED_ROUNDS)),
        "hysteresis_pct": float(getattr(args, "hysteresis_pct", DEFAULT_HYSTERESIS_PCT)),
        "run_fn": run_fn,
    }
    if tuning_dir is not None:
        kwargs["tuning_dir"] = tuning_dir

    try:
        return run_tune(**kwargs)
    except HybridAFDError:
        raise
    except FileNotFoundError as exc:
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            str(exc),
            fix="Verify tuning table / Metal shader paths or pass `--quant mxfp4`.",
        ) from exc
    except ValueError as exc:
        raise HybridAFDError("ERR_INVALID_ARGS", str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        code = "ERR_BINARY_MISSING" if ("Failed to compile" in msg or "clang++" in msg) else "ERR_INVALID_ARGS"
        raise HybridAFDError(code, msg) from exc


def format_tune_human(payload: dict[str, Any]) -> str:
    """Format `./hybridafd tune` results for human operators."""
    lines = [
        f"HybridAFD Autotuning — {payload.get('chip', 'Apple Silicon')} ({payload.get('chip_slug', '')})",
        f"  Status : {'PASS' if payload.get('ok') else 'FAIL'}",
    ]
    results = payload.get("results") or {}
    for qname in results:
        res = results[qname]
        status = "OK" if res.get("ok") else "FAIL"
        parts = [f"  [{qname:7s}] {status} ({res.get('mode', 'tune')})"]
        if "memcpy_floor_gbps" in res:
            parts.append(f"DRAM floor {res['memcpy_floor_gbps']:.1f} GB/s")
        if "entries" in res:
            parts.append(f"{res['entries']} entries")
        if int(res.get("stability_runs", 1)) > 1:
            parts.append(
                f"stability={'PASS' if res.get('stability_verified') else 'FAIL'} "
                f"({res['stability_runs']}x)"
            )
        if "tuning_file" in res:
            parts.append(f"-> {res['tuning_file']}")
        rep = res.get("replay")
        if isinstance(rep, dict):
            parts.append(
                f"replay {rep.get('winning_pso_wall_ms', 0.0):.2f} ms "
                f"({rep.get('unique_winning_pipelines', 0)} PSOs, parity={rep.get('all_parity_ok')})"
            )
        lines.append(" | ".join(parts))
    return "\n".join(lines)


__all__ = ["QUANT_FAMILIES", "format_tune_human", "run_tune_cmd"]
