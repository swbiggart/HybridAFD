#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HybridAFD CUDA Autotuning runner & tuning-table generator (`tools/cuda_tune_runner.py`).

Pure Python 3.9+ stdlib wrapper around `cuda/tune_kernels.cu`:
  1. Detects local NVIDIA GPU name and compute capability (`sm_120`/`sm_121`/etc.) via `nvidia-smi`.
  2. Compiles `cuda/tune_kernels.cu` into `.build/bin/hybridafd-tune-cuda` if missing (or `--rebuild`).
  3. Runs deterministic ABBA kernel sweep (<= 512 MiB VRAM, 0-ULP parity) with optional `--config`/`--dims`.
  4. Validates output against `hybridafd.tuning.v1` and writes `tuning/sm_<arch>_mxfp4.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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
from fabrictune.tournament import compare_stability_runs as _fabrictune_compare_stability_runs  # noqa: E402
from tools.tune_runner import (  # noqa: E402
    compact_tuning_document,
    format_compact_tuning_json,
    run_streaming_subprocess,
    validate_sweep_log_path,
    validate_tuning_schema,
    write_text_atomic,
)

DRIVER_SRC = REPO_ROOT / "cuda" / "tune_kernels.cu"
DRIVER_BIN = REPO_ROOT / ".build" / "bin" / "hybridafd-tune-cuda"
TUNING_DIR = REPO_ROOT / "tuning"
MAX_FOOTPRINT_MIB = 512.0


def detect_cuda_gpu(run_fn: Any = subprocess.run) -> dict[str, Any]:
    """Detect primary NVIDIA GPU name and SM arch slug via `nvidia-smi`."""
    try:
        proc = run_fn(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                name = parts[0]
                m = re.match(r"^(\d+)\.(\d+)$", parts[1])
                if m:
                    maj, minor = int(m.group(1)), int(m.group(2))
                    return {
                        "gpu_name": name,
                        "compute_cap": f"{maj}.{minor}",
                        "arch_slug": f"sm_{maj}{minor}",
                        "nvcc_arch": f"sm_{maj}{minor}a" if maj >= 12 else f"sm_{maj}{minor}",
                    }
    except OSError:
        pass
    return {
        "gpu_name": "NVIDIA GPU",
        "compute_cap": "unknown",
        "arch_slug": "sm_120",
        "nvcc_arch": "sm_120a",
    }


def ensure_cuda_driver_built(
    *,
    nvcc_arch: str = "sm_120a",
    driver_bin: Path = DRIVER_BIN,
    force_rebuild: bool = False,
    run_fn: Any = subprocess.run,
) -> Path:
    """Compile `cuda/tune_kernels.cu` via `make -C cuda tune-bin` if missing or forced."""
    driver_bin.parent.mkdir(parents=True, exist_ok=True)
    if not force_rebuild and driver_bin.is_file() and os.access(driver_bin, os.X_OK):
        return driver_bin
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).is_file() and shutil.which("nvcc") is None:
        raise FileNotFoundError("nvcc not found in PATH or /usr/local/cuda/bin/nvcc")
    cmd = ["make", "-C", str(REPO_ROOT / "cuda"), "tune-bin", f"NVCC={nvcc}", f"CUDA_ARCH={nvcc_arch}"]
    proc = run_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile cuda/tune_kernels.cu:\n{proc.stderr}\n{proc.stdout}")
    return driver_bin


def build_cuda_sweep_log_document(raw_doc: dict[str, Any]) -> dict[str, Any]:
    """Build a `hybridafd.tuning_sweep_log.v1` external sweep log from raw CUDA autotune output."""
    shapes_log: dict[str, list[dict[str, Any]]] = {}
    for ent in raw_doc.get("entries") or []:
        if not isinstance(ent, dict):
            continue
        sh = str(ent.get("shape") or "default")
        shapes_log.setdefault(sh, []).append(
            {
                "op": ent.get("op"),
                "batch": ent.get("batch"),
                "tuned_cfg": ent.get("cfg"),
                "tuned_us": ent.get("tuned_us"),
                "stats": ent.get("stats"),
                "candidates": ent.get("candidates") if isinstance(ent.get("candidates"), list) else [],
            }
        )
    return {
        "schema": TUNING_SWEEP_LOG_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chip": str(raw_doc.get("chip") or ""),
        "chip_slug": str(raw_doc.get("chip_slug") or ""),
        "quant": str(raw_doc.get("quant") or "mxfp4"),
        "shapes": shapes_log,
    }


def run_cuda_tune(
    *,
    arch: str = "auto",
    out_path: Path | None = None,
    sweep_log_path: Path | None = None,
    tuning_dir: Path = TUNING_DIR,
    config_path: str | Path | None = None,
    dims_spec: str | None = None,
    warmup: int = 5,
    iters: int = 25,
    interleaved_rounds: int = 15,
    hysteresis_pct: float = 1.5,
    deterministic: bool = True,
    stability_runs: int = 1,
    strict_stability: bool = False,
    verify_only: bool = False,
    rebuild: bool = False,
    driver_bin: Path | None = None,
    run_fn: Any = subprocess.run,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run CUDA autotuning (or verify an existing CUDA tuning table) under `hybridafd.tuning.v1`."""
    gpu = detect_cuda_gpu(run_fn=run_fn)
    arch_slug = gpu["arch_slug"] if arch == "auto" else arch
    nvcc_arch = f"{arch_slug}a" if (arch_slug.startswith("sm_12") and not arch_slug.endswith("a")) else arch_slug
    target_out = out_path if out_path is not None else (tuning_dir / f"{arch_slug}_mxfp4.json")
    if sweep_log_path is not None:
        validate_sweep_log_path(sweep_log_path, out_paths=[target_out])

    if verify_only:
        if not target_out.is_file():
            raise FileNotFoundError(f"CUDA tuning table not found: {target_out}")
        doc = json.loads(target_out.read_text(encoding="utf-8"))
        errs = validate_tuning_schema(doc)
        fp = float(doc.get("gpu_footprint_mib") or 0.0)
        if fp > MAX_FOOTPRINT_MIB:
            errs.append(f"gpu_footprint_mib {fp:.2f} exceeds {MAX_FOOTPRINT_MIB:.0f} MiB cap")
        return {
            "ok": len(errs) == 0,
            "mode": "verify-only",
            "gpu": gpu["gpu_name"],
            "arch_slug": arch_slug,
            "tuning_file": str(target_out),
            "entries": len(doc.get("entries") or []),
            "memcpy_floor_gbps": doc.get("memcpy_floor_gbps"),
            "errors": errs,
        }

    drv = driver_bin or ensure_cuda_driver_built(nvcc_arch=nvcc_arch, force_rebuild=rebuild, run_fn=run_fn)
    eff_runs = max(int(stability_runs), 2) if strict_stability else max(1, int(stability_runs))
    pass_docs: list[dict[str, Any]] = []

    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target_out.parent / f".{target_out.name}.tmp.{os.getpid()}"
    try:
        for _ in range(eff_runs):
            cmd = [
                str(drv),
                "--out",
                str(tmp_out),
                "--arch",
                arch_slug,
                "--warmup",
                str(warmup),
                "--iters",
                str(iters),
                "--rounds",
                str(interleaved_rounds),
                "--hysteresis-pct",
                str(hysteresis_pct),
                "--deterministic" if deterministic else "--no-deterministic",
            ]
            if config_path:
                cmd.extend(["--config", str(config_path)])
            if dims_spec:
                cmd.extend(["--dims", str(dims_spec)])
            proc = run_streaming_subprocess(cmd, on_event=on_event, run_fn=run_fn)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"hybridafd-tune-cuda failed (exit {proc.returncode}): {' '.join(cmd)}\n{proc.stderr}"
                )
            doc = json.loads(tmp_out.read_text(encoding="utf-8"))
            if doc.get("schema") != TUNING_SCHEMA:
                raise RuntimeError(f"Unexpected CUDA tuning schema: {doc.get('schema')!r}")
            errs = validate_tuning_schema(doc)
            if errs:
                raise RuntimeError(f"CUDA tuning table failed schema check: {errs}")
            fp = float(doc.get("gpu_footprint_mib") or 0.0)
            if fp > MAX_FOOTPRINT_MIB:
                raise RuntimeError(f"CUDA tuning footprint {fp:.2f} MiB exceeds {MAX_FOOTPRINT_MIB:.0f} MiB cap")
            pass_docs.append(doc)
    finally:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass

    stab = _fabrictune_compare_stability_runs(pass_docs)
    stab_ok = True if eff_runs == 1 else bool(stab["stability_verified"])
    raw_final_doc = dict(pass_docs[-1])
    if eff_runs >= 2:
        raw_final_doc["stability_runs"] = eff_runs
        raw_final_doc["stability_verified"] = bool(stab["stability_verified"])
        prov = dict(raw_final_doc.get("provenance") or {})
        prov["stability_runs"] = eff_runs
        prov["stability_verified"] = bool(stab["stability_verified"])
        raw_final_doc["provenance"] = prov

    final_doc = compact_tuning_document(raw_final_doc)

    # Persist winner-only tuning table atomically FIRST so sweep-log I/O errors never lose tuned winners.
    wrote = False
    if not (strict_stability and not stab_ok):
        write_text_atomic(target_out, format_compact_tuning_json(final_doc))
        wrote = True

    sweep_log_written: str | None = None
    if sweep_log_path is not None:
        validate_sweep_log_path(sweep_log_path, out_paths=[target_out])
        sweep_doc = build_cuda_sweep_log_document(raw_final_doc)
        write_text_atomic(sweep_log_path, json.dumps(sweep_doc, indent=2) + "\n")
        sweep_log_written = str(sweep_log_path)

    out_payload: dict[str, Any] = {
        "ok": stab_ok,
        "mode": "tune",
        "gpu": final_doc.get("chip", gpu["gpu_name"]),
        "arch_slug": final_doc.get("chip_slug", arch_slug),
        "tuning_file": str(target_out) if wrote else None,
        "wrote_table": wrote,
        "entries": len(final_doc.get("entries") or []),
        "memcpy_floor_gbps": final_doc.get("memcpy_floor_gbps"),
        "gpu_footprint_mib": final_doc.get("gpu_footprint_mib"),
        "stability_runs": eff_runs,
        "stability_verified": bool(stab["stability_verified"]) if eff_runs >= 2 else True,
        "stability_mismatches": stab["mismatches"],
    }
    if sweep_log_written is not None:
        out_payload["sweep_log"] = sweep_log_written
    return out_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run HybridAFD CUDA kernel autotuning (hybridafd.tuning.v1).")
    p.add_argument("--arch", default="auto", help="CUDA arch slug override (e.g. sm_120, sm_121).")
    p.add_argument("--out", default="", help="Output JSON path (default: tuning/sm_<arch>_mxfp4.json).")
    p.add_argument("--sweep-log", default="", help="Optional external artifact path (outside git) for raw sweep logs.")
    p.add_argument("--config", default="", help="Optional HF config.json path for shape-agnostic tuning.")
    p.add_argument("--dims", default="", help="Optional dynamic dims <H>:<I>:<topk>:<E>.")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--hysteresis-pct", type=float, default=1.5)
    p.add_argument("--deterministic", dest="deterministic", action="store_true", default=True)
    p.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    p.add_argument("--stability-runs", type=int, default=1)
    p.add_argument("--strict-stability", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        res = run_cuda_tune(
            arch=args.arch,
            out_path=Path(args.out) if args.out else None,
            sweep_log_path=Path(args.sweep_log).expanduser() if args.sweep_log else None,
            config_path=args.config or None,
            dims_spec=args.dims or None,
            warmup=args.warmup,
            iters=args.iters,
            interleaved_rounds=args.rounds,
            hysteresis_pct=args.hysteresis_pct,
            deterministic=args.deterministic,
            stability_runs=args.stability_runs,
            strict_stability=args.strict_stability,
            verify_only=args.verify_only,
            rebuild=args.rebuild,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"HybridAFD CUDA Autotuning on {res['gpu']} ({res['arch_slug']}): "
            f"ok={res['ok']} entries={res['entries']} memcpy={res.get('memcpy_floor_gbps')} GB/s "
            f"footprint={res.get('gpu_footprint_mib')} MiB table={res.get('tuning_file')}"
        )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
