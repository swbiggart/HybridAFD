# SPDX-License-Identifier: Apache-2.0
"""Typed error codes, deterministic exit codes, and JSON error formatting for HybridAFD CLI."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ErrorSpec:
    code: str
    exit_code: int
    summary: str
    default_fix: str


_ERROR_SPECS = (
    ErrorSpec(
        code="ERR_INVALID_ARGS",
        exit_code=2,
        summary="Required CLI arguments are missing or invalid.",
        default_fix="Run `./hybridafd --help-json` or `./hybridafd <cmd> --help` to inspect required flags.",
    ),
    ErrorSpec(
        code="ERR_NON_INTERACTIVE_MISSING_ARG",
        exit_code=2,
        summary="Required non-interactive argument (such as `--intelligence-file` for BYO-eval IQ goals) was omitted.",
        default_fix="Supply the required flag (e.g., `--intelligence-file <path>` for `--goal intelligence|balanced_iq|pareto`) or use an objective physics goal (`c1|prefill|batch|context|balanced`).",
    ),
    ErrorSpec(
        code="ERR_BINARY_MISSING",
        exit_code=10,
        summary="Required native worker or coordinator binary was not found.",
        default_fix="Build locally with `scripts/build_mac.sh` (Mac) or `scripts/build_cuda.sh` (Linux GPU), or pass `--binary <path>`.",
    ),
    ErrorSpec(
        code="ERR_CUDA_ARCH",
        exit_code=11,
        summary="NVIDIA CUDA driver missing or GPU compute capability is not Blackwell (`sm_120` / `sm_121`).",
        default_fix="Verify `nvidia-smi` on an RTX 5090 / RTX PRO 6000 (`sm_120`) or DGX Spark GB10 (`sm_121`) host.",
    ),
    ErrorSpec(
        code="ERR_WIRED_LIMIT",
        exit_code=12,
        summary="macOS `iogpu.wired_limit_mb` is non-zero; HybridAFD requires 0 to prevent wired-memory stalls and swap.",
        default_fix="Run `sudo sysctl iogpu.wired_limit_mb=0` on the Mac before starting the worker.",
    ),
    ErrorSpec(
        code="ERR_VRAM_CAP",
        exit_code=13,
        summary="GPU VRAM on the coordinator host is below the floor required for the selected model and local layers `K`.",
        default_fix="Lower `--local-layers <K>` or choose a smaller model via `./hybridafd plan`.",
    ),
    ErrorSpec(
        code="ERR_MAC_MEMORY_CAP",
        exit_code=14,
        summary="Apple Silicon unified memory is below the wired footprint required for remote routed experts.",
        default_fix="Increase `--local-layers <K>` (if GPU VRAM allows) or choose a smaller model via `./hybridafd plan`.",
    ),
    ErrorSpec(
        code="ERR_WEIGHTS_MISMATCH",
        exit_code=15,
        summary="Weights directory is missing required metadata or safetensors shards for the selected model and role.",
        default_fix="Run `./hybridafd download --model <slug> --role mac|gpu --local-layers <K> --dir <path>` or verify `--weights <dir>`.",
    ),
    ErrorSpec(
        code="ERR_UNSUPPORTED_MODEL",
        exit_code=16,
        summary="Requested model slug is not in `models/catalog.json` or incompatible with the host.",
        default_fix="Run `./hybridafd plan --list-presets --json` or `./hybridafd --help-json` to list supported catalog slugs.",
    ),
    ErrorSpec(
        code="ERR_BINARY_CHECKSUM",
        exit_code=17,
        summary="Prebuilt release binary archive is missing, unsafe, or failed SHA-256 verification.",
        default_fix="Re-run `python3 scripts/fetch_binaries.py` or build locally with `scripts/build_mac.sh` / `scripts/build_cuda.sh`.",
    ),
    ErrorSpec(
        code="ERR_NETWORK",
        exit_code=18,
        summary="Network or HTTP error occurred while downloading release binaries or checksums.",
        default_fix="Check network connectivity and release URL/tag, or build locally from source.",
    ),
    ErrorSpec(
        code="ERR_STRICT_WARNING",
        exit_code=19,
        summary="One or more soft pre-flight warnings were escalated to hard failures by `--strict`.",
        default_fix="Resolve the reported warnings or re-run without `--strict`.",
    ),
    ErrorSpec(
        code="ERR_DOWNLOAD_FAILED",
        exit_code=20,
        summary="Hugging Face checkpoint download command (`hf download`) failed or CLI is not installed.",
        default_fix="Install `huggingface_hub` (`pip install -U huggingface_hub`) or pass `--weights <local-dir>` for offline validation.",
    ),
    ErrorSpec(
        code="ERR_CONFIG_NOT_FOUND",
        exit_code=21,
        summary="Required configuration or catalog file is missing, unreadable, or invalid.",
        default_fix="Verify `models/catalog.json` or the requested file path exists and contains valid JSON.",
    ),
    ErrorSpec(
        code="ERR_AUTH_REQUIRED",
        exit_code=22,
        summary="Refusing to expose an unauthenticated service on a non-loopback network interface.",
        default_fix="Pass `--token` / `HYBRIDAFD_TOKEN` (worker) or `--api-key` / `HYBRIDAFD_API_KEY` (serve), or bind `127.0.0.1`.",
    ),
    ErrorSpec(
        code="ERR_WORKER_UNREACHABLE",
        exit_code=23,
        summary="Live TCP handshake (`AFD_OP_HELLO` / `AFD_OP_MODEL_INFO` / `AFD_OP_PING`) with the Mac worker failed.",
        default_fix="Verify `./hybridafd worker` is running on the Mac, the LAN IP/port is reachable, and `--token` + `--model` + `--local-layers` match.",
    ),
    ErrorSpec(
        code="ERR_DISK_SPACE",
        exit_code=24,
        summary="Insufficient free disk space for model download or temporary shard/table preparation (< 1.10x required).",
        default_fix="Free disk space or choose a target directory on a volume with at least 1.10x the required storage budget.",
    ),
    ErrorSpec(
        code="ERR_SUBOPTIMAL_FABRIC",
        exit_code=25,
        summary="Interconnect fabric failed wired requirement (`--require-wired`) or fell below hard floor (< 100 Mb/s or RTT > 20 ms).",
        default_fix="Bind both hosts explicitly to wired 10GbE / USB4 / Thunderbolt 5 interfaces and align MTU before retrying.",
    ),
    ErrorSpec(
        code="ERR_NO_FEASIBLE_CANDIDATE",
        exit_code=26,
        summary="Models fit rig memory, but zero candidates cleared the requested `--min-tok-s` / `--min-ctx` / `--min-quality` floors.",
        default_fix="Inspect `details.near_misses` and relax `--min-tok-s`, `--min-ctx`, `--min-quality`, or switch `--floor-mode point`.",
    ),
    ErrorSpec(
        code="ERR_FINGERPRINT_AUDIT",
        exit_code=28,
        summary="Fingerprint input validation failed.",
        default_fix="Check the selected Git refs, dependency registration, roles, and receipt metadata.",
    ),
    ErrorSpec(
        code="ERR_LIVE_VERIFY_FAILED",
        exit_code=27,
        summary="Live verification failed a fail-closed guard (K mismatch, draft active, swap, or /afd_stats).",
        default_fix="Verify /afd_stats reports matching local_layers, drafter_mode='none'|'off', and swap_used_mb=0.0.",
    ),
)

ERROR_REGISTRY = {spec.code: spec for spec in _ERROR_SPECS}
if len(ERROR_REGISTRY) != len(_ERROR_SPECS):
    raise ValueError("Duplicate CLI error code")


class HybridAFDError(Exception):
    """Typed CLI exception with deterministic exit code and actionable remediation."""

    def __init__(
        self,
        code: str,
        message: str,
        fix: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if code not in ERROR_REGISTRY:
            raise ValueError(f"Unknown HybridAFD error code: {code}")
        spec = ERROR_REGISTRY[code]
        self.code = code
        self.exit_code = spec.exit_code
        self.message = message
        self.fix = fix or spec.default_fix
        self.details = details or {}
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "code": self.code,
            "message": self.message,
            "fix": self.fix,
        }
        if self.details:
            payload["details"] = self.details
        return payload


def error_codes_schema() -> list[dict[str, Any]]:
    """Return structured error code catalog for `--help-json` (unique canonical exit codes)."""
    by_exit: dict[int, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for spec in ERROR_REGISTRY.values():
        existing = by_exit.get(spec.exit_code)
        if existing is not None:
            existing.setdefault("aliases", []).append(spec.code)
            continue
        entry: dict[str, Any] = {
            "code": spec.code,
            "exit_code": spec.exit_code,
            "summary": spec.summary,
            "default_fix": spec.default_fix,
        }
        by_exit[spec.exit_code] = entry
        ordered.append(entry)
    return ordered
