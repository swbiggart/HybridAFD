#!/usr/bin/env python3
"""Shared HybridAFD contributor pre-flight, linting, privacy/hygiene, and 4-lane gate verifier.

Used identically by both local `python3 tools/preflight.py` and GitHub Actions `.github/workflows/ci.yml`.
Zero third-party Python dependencies (Python 3.9+ stdlib only). Optional external linters
(`ruff`, `shellcheck`, `zig`) are invoked via subprocess when available and strictly enforced
when `--strict-tools` is set.
"""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable
from collections.abc import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli.receipt_evidence import loads as load_receipt  # noqa: E402
from cli.schemas import (  # noqa: E402
    BENCHMARK_SCHEMA,
    CATALOG_SCHEMA,
    LEGACY_RECEIPT_ALLOWLIST,
    STANDALONE_BASELINE_SCHEMA,
)

LANES = ("auto", "receipt", "profile", "kernel", "code")
MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024  # 2 MiB repo bloat guard

KERNEL_SUFFIXES = {
    ".zig",
    ".cu",
    ".cuh",
    ".metal",
    ".m",
    ".mm",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
}
KERNEL_DIRS = {"cuda", "metal", "native"}

# Privacy & secret hygiene patterns (lines containing `preflight:allow` are exempt).
RE_HOME_PATH = re.compile(
    r"(?:/Users/|/home/)[A-Za-z0-9._-]+/|/srv/(?:backup|llm)/"  # preflight:allow
)
RE_PRIVATE_IPV4 = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"
)
RE_MDNS_HOST = re.compile(
    r"\b[A-Za-z0-9][A-Za-z0-9_-]*\.(?:lan|local)\b", re.IGNORECASE
)
RE_SECRET_TOKEN = re.compile(
    r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{12,}|hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16})\b"
)
PRIVACY_FORBIDDEN_FILENAMES = frozenset({"hybridafd.lock.json", "hybridafd.toml"})
ALLOW_MARKER = "preflight:allow"

# Public terminology & link hygiene patterns (lines containing `preflight:allow` are exempt).
RE_LEGACY_TIER_JARGON = re.compile(r"\bTier\s+[13]\b", re.IGNORECASE)
RE_DISALLOWED_MARKETING_SLANG = re.compile(r"\bbe" + r"ast[\s_-]*mode\b", re.IGNORECASE)
RE_REDHAT_OFFICIAL = re.compile(
    r"RedHatAI[^\n]*\bofficial\b|\bofficial\b[^\n]*RedHatAI",
    re.IGNORECASE,
)
RE_MD_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")

# Default directories/files scanned when no --files or git diff is supplied on a clean checkout.
DEFAULT_SCAN_ROOTS = (
    "cli",
    "dashboard",
    "docs",
    "models",
    "packages/fabrictune",
    "tools",
    "tuning",
    "metal/kernels",
    ".github",
)
DEFAULT_SCAN_FILES = (
    "README.md",
    "hybridafd",
    "pyproject.toml",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "bench/gate5_roofline.py",
    "bench/test_gate5_roofline.py",
)

IGNORED_DIR_PARTS = {
    ".git",
    ".build",
    "__pycache__",
    "third_party",
    ".venv",
    "venv",
    "node_modules",
}


def _is_valid_ipv4(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        return all(0 <= int(p) <= 255 for p in parts)
    except ValueError:
        return False


def _is_rfc5737_or_loopback(ip: str) -> bool:
    return (
        ip.startswith("192.0.2.")
        or ip.startswith("198.51.100.")
        or ip.startswith("203.0.113.")
        or ip.startswith("127.")
        or ip == "0.0.0.0"
    )


def _is_test_fixture_path(path: Path, root: Path) -> bool:
    """Return True if path is a scoped unit-test or test-fixture file exempt from privacy literals."""
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    name = relative.name
    parts_lower = {p.lower() for p in relative.parts}
    if "benchmarks" in parts_lower and relative.suffix.lower() == ".json":
        return False
    if "fixtures" in parts_lower:
        return True
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py") or name.endswith("_test.sh"):
        return True
    return False


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def _is_shell_script(path: Path) -> bool:
    if path.suffix in {".sh", ".bash"}:
        return True
    if path.suffix:
        return False
    try:
        with path.open("rb") as fh:
            first = fh.readline(128).decode("utf-8", errors="ignore")
        return first.startswith("#!") and ("sh" in first or "bash" in first)
    except OSError:
        return False


def _is_python_script(path: Path) -> bool:
    if path.suffix == ".py":
        return True
    if path.suffix:
        return False
    try:
        with path.open("rb") as fh:
            first = fh.readline(128).decode("utf-8", errors="ignore")
        return first.startswith("#!") and "python" in first
    except OSError:
        return False


def _rel_display(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path)


def is_simulated_receipt(receipt: dict[str, Any]) -> bool:
    """Return True if a receipt represents simulated hardware (bool True or metadata dict)."""
    rig = receipt.get("rig")
    if isinstance(rig, dict):
        sim = rig.get("simulated")
        if isinstance(sim, bool) and sim:
            return True
        if isinstance(sim, dict) and len(sim) > 0:
            return True
    topo = receipt.get("topology")
    if isinstance(topo, dict):
        for node in topo.get("nodes") or []:
            if isinstance(node, dict):
                nsim = node.get("simulated")
                if (isinstance(nsim, bool) and nsim) or (isinstance(nsim, dict) and len(nsim) > 0):
                    return True
    return False


def _receipt_model_key(receipt: dict[str, Any]) -> str:
    topo = receipt.get("topology") or {}
    model = topo.get("model") or {}
    raw = str(model.get("id") or model.get("name") or receipt.get("model") or "").strip().lower()
    if "/" in raw:
        raw = raw.split("/")[-1]
    return re.sub(r"[^a-z0-9]+", "-", raw).strip("-")


def _receipt_rig_key(receipt: dict[str, Any]) -> str:
    rig = receipt.get("rig") or {}
    raw = str(rig.get("id") or rig.get("short_name") or rig.get("name") or "").strip().lower()
    sim = rig.get("simulated")
    target = str(sim.get("target") or "").strip().lower() if isinstance(sim, dict) else ""
    if target:
        # Replace e.g. `sim-5090` or `32gb-sim` with the simulated target device (`rtx 5090`)
        target_slug = re.sub(r"[^a-z0-9]+", "-", target).strip("-")
        if re.search(r"\b(?:\d+gb[-\s_]*)?sim(?:ulated)?(?:[-\s_]*[a-z0-9]+)?\b", raw):
            raw = re.sub(
                r"\b(?:\d+gb[-\s_]*)?sim(?:ulated)?(?:[-\s_]*(?:" + re.escape(target_slug.split("-")[-1]) + r"))?\b",
                target_slug,
                raw,
                count=1,
            )
    else:
        raw = re.sub(r"\bsim(?:ulated)?[-\s_]*", "", raw)
    norm = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    # Normalize optional `1x-` single-node prefix so `1x-rtx-5090-...` matches `rtx-5090-...`
    norm = re.sub(r"^1x-", "", norm)
    return norm


def _load_json_safe(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        obj = load_receipt(path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            return None, "JSON root must be an object"
        return obj, None
    except Exception as exc:
        return None, str(exc)


def _is_legacy_non_v1_receipt(path: Path, obj: dict[str, Any]) -> bool:
    """Identify explicitly allowlisted schema-less probe files in benchmarks/receipts/."""
    if obj.get("schema") is not None:
        return False
    return path.name in LEGACY_RECEIPT_ALLOWLIST


def _is_archived_benchmark(path: Path) -> bool:
    """Return True if path lives under benchmarks/archive/ (retired historical lab receipts/baselines)."""
    parts_lower = [p.lower() for p in path.parts]
    for idx in range(len(parts_lower) - 1):
        if parts_lower[idx] == "benchmarks" and parts_lower[idx + 1] == "archive":
            return True
    return False


def _is_under_baselines_dir(path: Path) -> bool:
    parts_lower = [p.lower() for p in path.parts]
    for idx in range(len(parts_lower) - 1):
        if parts_lower[idx] == "benchmarks" and parts_lower[idx + 1] == "baselines":
            return True
    return False


def _is_baseline_json(path: Path) -> bool:
    """Classify standalone baselines strictly by schema (`hybridafd.standalone_baseline.v1`), never by path."""
    if path.suffix.lower() != ".json" or not path.is_file():
        return False
    if _is_archived_benchmark(path):
        return False
    obj, err = _load_json_safe(path)
    return err is None and obj is not None and obj.get("schema") == STANDALONE_BASELINE_SCHEMA


def _is_receipt_json(path: Path) -> bool:
    if path.suffix.lower() != ".json" or not path.is_file():
        return False
    if _is_archived_benchmark(path):
        return False
    obj, err = _load_json_safe(path)
    if err is None and obj is not None:
        if obj.get("schema") in (BENCHMARK_SCHEMA, STANDALONE_BASELINE_SCHEMA):
            return True
        if _is_legacy_non_v1_receipt(path, obj):
            return False
    parts_lower = [p.lower() for p in path.parts]
    return "receipts" in parts_lower or ("baselines" in parts_lower and "benchmarks" in parts_lower)


def _is_anchor_receipt(obj: dict[str, Any], path: Path, repo_root: Path) -> bool:
    """Resolve whether a receipt or standalone baseline is an anchor (honors explicit bool & catalog metadata)."""
    rel = _rel_display(path, repo_root)
    try:
        from bench.validate_receipts import resolve_is_anchor

        return resolve_is_anchor(obj, rel_path=rel, repo_root=repo_root)
    except Exception:
        if isinstance(obj.get("anchor"), bool):
            return bool(obj["anchor"])
        return True


def discover_target_files(
    repo_root: Path,
    explicit_files: Sequence[str] | None = None,
    base_ref: str | None = None,
) -> list[Path]:
    """Resolve the list of files to verify."""
    root = repo_root.resolve()
    if explicit_files:
        resolved: list[Path] = []
        seen: set[Path] = set()
        for raw in explicit_files:
            p = Path(raw)
            if not p.is_absolute():
                p = root / p
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and not (set(child.parts) & IGNORED_DIR_PARTS):
                        rp = child.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            resolved.append(rp)
            elif p.exists():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    resolved.append(rp)
            else:
                # Keep non-existent explicit path so callers receive a clear error.
                resolved.append(p)
        return resolved

    # Try git diff against base_ref when specified (e.g. CI PR runs).
    # Use core.quotepath=off and -z so non-ASCII/quoted filenames are never skipped.
    if base_ref:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=off", "diff", "-z", "--name-only", "--diff-filter=ACMR", f"{base_ref}...HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            files = [
                (root / raw).resolve()
                for raw in proc.stdout.split("\x00")
                if raw and (root / raw).is_file()
            ]
            # Return even if empty (e.g. deletion-only or submodule-pointer PRs) so we
            # never silently fall through to a full-repo kernel-lane scan.
            return files

    # Try local working-tree modifications (staged + unstaged + untracked).
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=off", "status", "--porcelain", "-z", "-uall"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout:
        changed: list[Path] = []
        seen_c: set[Path] = set()
        tokens = proc.stdout.split("\x00")
        idx = 0
        while idx < len(tokens):
            entry = tokens[idx]
            idx += 1
            if len(entry) < 4:
                continue
            status = entry[:2]
            rel = entry[3:]
            # Rename/copy entries in porcelain -z emit an extra NUL-terminated orig path right after
            if "R" in status or "C" in status:
                idx += 1
            if "D" in status:
                continue
            p = root / rel
            if p.is_file():
                rp = p.resolve()
                if rp not in seen_c:
                    seen_c.add(rp)
                    changed.append(rp)
        if changed:
            return changed

    # Clean working tree fallback: scan contributor-owned repo surfaces.
    collected: list[Path] = []
    seen_all: set[Path] = set()
    for rel_file in DEFAULT_SCAN_FILES:
        fp = root / rel_file
        if fp.is_file():
            rp = fp.resolve()
            if rp not in seen_all:
                seen_all.add(rp)
                collected.append(rp)
    for rel_dir in DEFAULT_SCAN_ROOTS:
        dp = root / rel_dir
        if dp.is_dir():
            for child in sorted(dp.rglob("*")):
                if child.is_file() and not (set(child.parts) & IGNORED_DIR_PARTS):
                    rp = child.resolve()
                    if rp not in seen_all:
                        seen_all.add(rp)
                        collected.append(rp)
    return collected


def _catalog_kernel_dep_paths(repo_root: Path) -> set[str]:
    """Return all repo-relative paths declared in models/catalog.json['kernel_deps']."""
    cat_path = repo_root / "models" / "catalog.json"
    if not cat_path.is_file():
        return set()
    try:
        data = json.loads(cat_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    kd = data.get("kernel_deps")
    if not isinstance(kd, dict):
        return set()
    out: set[str] = set()
    for val in kd.values():
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    out.add(item.strip().lstrip("./"))
    return out


def detect_lane(target_files: Sequence[Path], repo_root: Path) -> str:
    """Auto-detect contribution lane (`receipt`, `profile`, `kernel`, `code`) from target files."""
    has_kernel = False
    has_profile = False
    has_receipt = False
    kernel_dep_paths = _catalog_kernel_dep_paths(repo_root)

    for path in target_files:
        resolved_path = path if path.is_absolute() else (repo_root / path)
        rel = _rel_display(resolved_path, repo_root)
        parts = Path(rel).parts
        is_cpu_zig_test = (
            bool(parts and parts[0] == "tests")
            and resolved_path.suffix.lower() == ".zig"
            and rel not in kernel_dep_paths
        )
        is_standalone_prober = (
            len(parts) >= 2
            and parts[0] == "packages"
            and parts[1] == "fabrictune"
            and rel not in kernel_dep_paths
        )
        if not is_cpu_zig_test and not is_standalone_prober and (
            resolved_path.suffix.lower() in KERNEL_SUFFIXES
            or (parts and parts[0] in KERNEL_DIRS)
            or rel in kernel_dep_paths
        ):
            has_kernel = True
        if rel == "models/catalog.json" or (parts and parts[0] == "profiles"):
            has_profile = True
        if _is_receipt_json(resolved_path):
            has_receipt = True

    if has_kernel:
        return "kernel"
    if has_profile:
        return "profile"
    if has_receipt:
        return "receipt"
    return "code"


def _scrub_text(path: Path) -> str:
    """Inspect stored text and decoded fields, including escaped JSON strings."""
    if path.suffix.lower() != ".json":
        return path.read_text(encoding="utf-8", errors="replace")
    text = path.read_text(encoding="utf-8")
    curated = path.parent.name in ("receipts", "baselines") and path.parent.parent.name == "benchmarks"
    if not curated and "packed_evidence" not in text and "\\u" not in text and "\\/" not in text:
        return text
    doc = load_receipt(text)
    if curated and not isinstance(doc, dict):
        raise ValueError("receipt root is not an object")
    expanded = json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=1)
    # An expanded top-level record has no remaining packed fields. No
    # nested or wrapped receipt may hide a second opaque block.
    if '"packed_evidence":' in expanded:
        raise ValueError("nested packed receipt evidence")
    return text + "\n" + expanded


def check_privacy_and_size(
    target_files: Sequence[Path],
    repo_root: Path,
    *,
    max_file_bytes: int = MAX_FILE_SIZE_BYTES,
) -> list[dict[str, Any]]:
    """Run blocking privacy-pattern scrub and >2 MB repo bloat guard."""
    size_violations: list[dict[str, Any]] = []
    privacy_violations: list[dict[str, Any]] = []
    scanned_count = 0

    for path in target_files:
        rel = _rel_display(path, repo_root)
        if not path.exists():
            size_violations.append({"file": rel, "error": "file not found"})
            continue
        if path.name in PRIVACY_FORBIDDEN_FILENAMES and not _is_test_fixture_path(path, repo_root):
            privacy_violations.append(
                {
                    "file": rel,
                    "line": 0,
                    "kind": "forbidden_local_state_file",
                    "match": path.name,
                }
            )
        size = path.stat().st_size
        if size > max_file_bytes:
            size_violations.append(
                {
                    "file": rel,
                    "size_bytes": size,
                    "limit_bytes": max_file_bytes,
                }
            )
        if _is_test_fixture_path(path, repo_root) or (path.suffix.lower() != ".json" and _is_binary_file(path)):
            continue
        scanned_count += 1
        try:
            text = _scrub_text(path)
        except (TypeError, ValueError, RecursionError, OverflowError):
            privacy_violations.append({"file": rel, "line": 0, "kind": "invalid_receipt_evidence", "match": ""})
            continue
        except OSError as exc:
            privacy_violations.append({"file": rel, "line": 0, "kind": "read_error", "match": str(exc)})
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            if ALLOW_MARKER in line and path.suffix.lower() != ".json":
                continue
            for m in RE_HOME_PATH.finditer(line):
                privacy_violations.append(
                    {"file": rel, "line": lineno, "kind": "local_home_path", "match": m.group(0)}
                )
            for m in RE_PRIVATE_IPV4.finditer(line):
                ip = m.group(0)
                if _is_valid_ipv4(ip) and not _is_rfc5737_or_loopback(ip):
                    privacy_violations.append(
                        {"file": rel, "line": lineno, "kind": "private_lan_ip", "match": ip}
                    )
            for m in RE_MDNS_HOST.finditer(line):
                # Ignore struct field accesses on `.local` identifiers in native code (preflight:allow)
                # (still flag `.local` inside string literals or any `.lan` hostname).
                if (
                    m.group(0).lower().endswith(".local")
                    and Path(rel).suffix in KERNEL_SUFFIXES
                    and not re.search(r"""["'][^"']*""" + re.escape(m.group(0)), line)
                ):
                    continue
                privacy_violations.append(
                    {"file": rel, "line": lineno, "kind": "local_mdns_host", "match": m.group(0)}
                )
            for m in RE_SECRET_TOKEN.finditer(line):
                token = m.group(0)
                redacted = token[:6] + "..." if len(token) > 8 else "***"
                privacy_violations.append(
                    {"file": rel, "line": lineno, "kind": "secret_token", "match": redacted}
                )

    checks: list[dict[str, Any]] = []
    if size_violations:
        checks.append(
            {
                "id": "repo_size_guard",
                "status": "fail",
                "message": f"{len(size_violations)} file(s) exceed the {max_file_bytes // (1024 * 1024)} MB limit or are missing.",
                "fix": "Remove large logs/weights/binaries from the commit; keep individual tracked files <= 2 MB.",
                "details": {"violations": size_violations},
            }
        )
    else:
        checks.append(
            {
                "id": "repo_size_guard",
                "status": "pass",
                "message": f"All {len(target_files)} target file(s) are <= {max_file_bytes // (1024 * 1024)} MB.",
                "details": {"checked_files": len(target_files), "limit_bytes": max_file_bytes},
            }
        )

    if privacy_violations:
        checks.append(
            {
                "id": "privacy_hygiene",
                "status": "fail",
                "message": f"Found {len(privacy_violations)} privacy/secret leak(s) across scanned text files.",
                "fix": "Strip local /Users/ or /home/ paths, private LAN IPs, .lan/.local hostnames, and tokens before committing.",
                "details": {"violations": privacy_violations[:50], "total_violations": len(privacy_violations)},
            }
        )
    else:
        checks.append(
            {
                "id": "privacy_hygiene",
                "status": "pass",
                "message": f"Privacy & secret hygiene clean across {scanned_count} text file(s).",
                "details": {"scanned_files": scanned_count},
            }
        )
    return checks


def check_linters(
    target_files: Sequence[Path],
    repo_root: Path,
    *,
    strict_tools: bool = False,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Run fast, low-noise linters (`ruff`, `shellcheck`, `zig fmt --check`) + zero-dep syntax checks."""
    checks: list[dict[str, Any]] = []
    py_files = [p for p in target_files if p.is_file() and _is_python_script(p)]
    sh_files = [p for p in target_files if p.is_file() and _is_shell_script(p)]
    zig_files = [p for p in target_files if p.is_file() and p.suffix == ".zig"]

    # 1. Python syntax + ruff check
    if py_files:
        syntax_errors: list[str] = []
        for pf in py_files:
            try:
                py_compile.compile(str(pf), doraise=True)
            except py_compile.PyCompileError as exc:
                syntax_errors.append(f"{_rel_display(pf, repo_root)}: {exc.msg}")
        if syntax_errors:
            checks.append(
                {
                    "id": "python_syntax",
                    "status": "fail",
                    "message": f"Python syntax check failed on {len(syntax_errors)} file(s).",
                    "fix": "Fix Python syntax errors reported in details.errors.",
                    "details": {"errors": syntax_errors},
                }
            )
        else:
            checks.append(
                {
                    "id": "python_syntax",
                    "status": "pass",
                    "message": f"Python syntax OK ({len(py_files)} file(s)).",
                    "details": {"files": len(py_files)},
                }
            )

        ruff_bin = which_fn("ruff")
        if not ruff_bin:
            checks.append(
                {
                    "id": "lint_ruff",
                    "status": "fail" if strict_tools else "skipped_missing_tool",
                    "message": "`ruff` binary not found in PATH."
                    + (" (--strict-tools enabled)" if strict_tools else " (skipped locally)"),
                    "fix": "Install ruff: `pip install ruff` or `brew install ruff`.",
                    "details": {"tool": "ruff", "files": len(py_files)},
                }
            )
        else:
            cmd = [ruff_bin, "check"]
            pyproject = repo_root / "pyproject.toml"
            if pyproject.is_file():
                cmd.extend(["--config", str(pyproject)])
            cmd.extend(str(p) for p in py_files)
            proc = run_fn(cmd, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            if proc.returncode == 0:
                checks.append(
                    {
                        "id": "lint_ruff",
                        "status": "pass",
                        "message": f"ruff check passed ({len(py_files)} Python file(s)).",
                        "details": {"files": len(py_files)},
                    }
                )
            else:
                checks.append(
                    {
                        "id": "lint_ruff",
                        "status": "fail",
                        "message": "ruff check reported lint issues.",
                        "fix": "Run `ruff check --fix` or resolve the listed findings.",
                        "details": {"output": (proc.stdout + "\n" + proc.stderr).strip()[:4000]},
                    }
                )

    # 2. Shell syntax + shellcheck -S warning
    if sh_files:
        bash_bin = which_fn("bash")
        if bash_bin:
            bash_errs: list[str] = []
            for sf in sh_files:
                proc = run_fn(
                    [bash_bin, "-n", str(sf)],
                    cwd=str(repo_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    bash_errs.append(f"{_rel_display(sf, repo_root)}: {proc.stderr.strip()}")
            checks.append(
                {
                    "id": "shell_syntax",
                    "status": "fail" if bash_errs else "pass",
                    "message": (
                        f"bash -n failed on {len(bash_errs)} script(s)."
                        if bash_errs
                        else f"bash -n syntax OK ({len(sh_files)} script(s))."
                    ),
                    "fix": "Fix shell syntax errors." if bash_errs else "",
                    "details": {"errors": bash_errs} if bash_errs else {"files": len(sh_files)},
                }
            )

        sc_bin = which_fn("shellcheck")
        if not sc_bin:
            checks.append(
                {
                    "id": "lint_shellcheck",
                    "status": "fail" if strict_tools else "skipped_missing_tool",
                    "message": "`shellcheck` binary not found in PATH."
                    + (" (--strict-tools enabled)" if strict_tools else " (skipped locally)"),
                    "fix": "Install shellcheck: `brew install shellcheck` or `sudo apt-get install shellcheck`.",
                    "details": {"tool": "shellcheck", "files": len(sh_files)},
                }
            )
        else:
            cmd = [sc_bin, "-S", "warning", *(str(p) for p in sh_files)]
            proc = run_fn(cmd, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            checks.append(
                {
                    "id": "lint_shellcheck",
                    "status": "pass" if proc.returncode == 0 else "fail",
                    "message": (
                        f"shellcheck passed ({len(sh_files)} shell file(s))."
                        if proc.returncode == 0
                        else "shellcheck reported warnings/errors."
                    ),
                    "fix": "" if proc.returncode == 0 else "Fix shellcheck warnings (`shellcheck -S warning <file>`).",
                    "details": (
                        {"files": len(sh_files)}
                        if proc.returncode == 0
                        else {"output": (proc.stdout + "\n" + proc.stderr).strip()[:4000]}
                    ),
                }
            )

    # 3. Zig fmt --check (when .zig files are present/changed)
    if zig_files:
        zig_bin = which_fn("zig")
        if not zig_bin:
            checks.append(
                {
                    "id": "lint_zig_fmt",
                    "status": "fail" if strict_tools else "skipped_missing_tool",
                    "message": "`zig` binary not found in PATH."
                    + (" (--strict-tools enabled)" if strict_tools else " (skipped locally)"),
                    "fix": "Install zig: `brew install zig` or download from https://ziglang.org/download/.",
                    "details": {"tool": "zig", "files": len(zig_files)},
                }
            )
        else:
            cmd = [zig_bin, "fmt", "--check", *(str(p) for p in zig_files)]
            proc = run_fn(cmd, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            checks.append(
                {
                    "id": "lint_zig_fmt",
                    "status": "pass" if proc.returncode == 0 else "fail",
                    "message": (
                        f"zig fmt --check passed ({len(zig_files)} Zig file(s))."
                        if proc.returncode == 0
                        else "zig fmt --check found unformatted Zig file(s)."
                    ),
                    "fix": "" if proc.returncode == 0 else "Run `zig fmt <files>` to format Zig sources.",
                    "details": (
                        {"files": len(zig_files)}
                        if proc.returncode == 0
                        else {"output": (proc.stdout + "\n" + proc.stderr).strip()[:4000]}
                    ),
                }
            )

    return checks


def _find_existing_sim_predecessor(receipt: dict[str, Any], receipt_path: Path, repo_root: Path) -> Path | None:
    """Return an existing SIM receipt in benchmarks/receipts/ matching this receipt's (model, rig)."""
    receipts_dir = repo_root / "benchmarks" / "receipts"
    if not receipts_dir.is_dir():
        return None
    target_model = _receipt_model_key(receipt)
    target_rig = _receipt_rig_key(receipt)
    if not target_model or not target_rig:
        return None
    resolved_self = receipt_path.resolve()
    for cand in sorted(receipts_dir.rglob("*.json")):
        if cand.resolve() == resolved_self:
            continue
        obj, err = _load_json_safe(cand)
        if err or obj is None:
            continue
        if not is_simulated_receipt(obj):
            continue
        if _receipt_model_key(obj) == target_model and _receipt_rig_key(obj) == target_rig:
            return cand
    return None


def _basic_receipt_errors(obj: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if obj.get("schema") != BENCHMARK_SCHEMA:
        errs.append(f"schema must be {BENCHMARK_SCHEMA!r}, got {obj.get('schema')!r}")
    for req in ("id", "title", "rig", "topology", "config", "metrics"):
        if not obj.get(req):
            errs.append(f"missing required field '{req}'")
    return errs


def check_publish_tiles(
    repo_root: Path,
    *,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Run `dashboard/publish_tiles.py --check` (zero Chrome) when present in the repo."""
    pub = repo_root / "dashboard" / "publish_tiles.py"
    if not pub.is_file():
        return {
            "id": "publish_tiles_check",
            "status": "skipped_not_present",
            "message": "dashboard/publish_tiles.py not present in this checkout (skipped).",
            "details": {"script": "dashboard/publish_tiles.py"},
        }
    proc = run_fn(
        [sys.executable, str(pub), "--check"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return {
            "id": "publish_tiles_check",
            "status": "pass",
            "message": "publish_tiles.py --check passed (SVG cards, README, docs/configs, STUDIO, GALLERY & PNG manifest fresh).",
            "details": {"output": proc.stdout.strip()[:1000]},
        }
    return {
        "id": "publish_tiles_check",
        "status": "fail",
        "message": "Generated cards, README blocks, config pages, STUDIO.md, GALLERY.md, or PNG manifest are stale.",
        "fix": "Regenerate with `python3 dashboard/publish_tiles.py`.",
        "details": {"output": (proc.stdout + "\n" + proc.stderr).strip()[:2000]},
    }


def _strip_markdown_fences(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def check_docs_integrity_and_terminology(
    target_files: Sequence[Path],
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Enforce relative Markdown link integrity and public terminology hygiene across docs & scanned files."""
    checks: list[dict[str, Any]] = []
    root = repo_root.resolve()

    # Collect public docs in repo + any markdown files in target_files
    public_doc_paths: list[Path] = []
    seen_docs: set[Path] = set()
    for rel in ("README.md", "AGENTS.md", "llms.txt", "CONTRIBUTING.md"):
        p = root / rel
        if p.is_file():
            rp = p.resolve()
            if rp not in seen_docs:
                seen_docs.add(rp)
                public_doc_paths.append(rp)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        for p in sorted(docs_dir.rglob("*.md")):
            if p.is_file():
                rp = p.resolve()
                if rp not in seen_docs:
                    seen_docs.add(rp)
                    public_doc_paths.append(rp)
    for p in target_files:
        if p.is_file() and p.suffix.lower() == ".md":
            rp = p.resolve()
            if rp not in seen_docs:
                seen_docs.add(rp)
                public_doc_paths.append(rp)

    # 1. Relative link & image integrity on README.md + docs/**/*.md
    broken_links: list[str] = []
    for doc_p in public_doc_paths:
        rel = _rel_display(doc_p, root)
        if not (rel == "README.md" or rel.startswith("docs/")):
            continue
        body = _strip_markdown_fences(doc_p.read_text(encoding="utf-8", errors="replace"))
        for match in RE_MD_LINK.finditer(body):
            raw_target = match.group(1).strip().strip("<>")
            if not raw_target or raw_target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target_no_anchor = raw_target.split("#", 1)[0].split("?", 1)[0]
            if not target_no_anchor:
                continue
            resolved = (doc_p.parent / target_no_anchor).resolve()
            if not resolved.exists():
                broken_links.append(f"{rel}: broken relative link '{raw_target}'")

    if public_doc_paths:
        checks.append(
            {
                "id": "docs_link_integrity",
                "status": "fail" if broken_links else "pass",
                "message": (
                    f"Found {len(broken_links)} broken relative Markdown link(s) or image(s)."
                    if broken_links
                    else f"All relative Markdown links & images verified across {len(public_doc_paths)} doc(s)."
                ),
                "fix": "Fix broken relative paths and re-run `python3 tools/preflight.py`." if broken_links else "",
                "details": {"broken_links": broken_links[:50]} if broken_links else {"checked_docs": len(public_doc_paths)},
            }
        )

    # 2. Terminology hygiene: ban legacy tier jargon, RedHatAI "official" misattribution, and disallowed slang
    term_violations: list[dict[str, Any]] = []
    # Check public docs for legacy tier labels + RedHatAI official + disallowed slang
    for doc_p in public_doc_paths:
        rel = _rel_display(doc_p, root)
        if _is_test_fixture_path(doc_p, root):
            continue
        text = doc_p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if ALLOW_MARKER in line:
                continue
            if RE_LEGACY_TIER_JARGON.search(line):
                term_violations.append({"file": rel, "line": lineno, "kind": "legacy_tier_jargon", "text": line.strip()[:160]})
            if RE_REDHAT_OFFICIAL.search(line):
                term_violations.append({"file": rel, "line": lineno, "kind": "redhatai_official_misattribution", "text": line.strip()[:160]})
            if RE_DISALLOWED_MARKETING_SLANG.search(line):
                term_violations.append({"file": rel, "line": lineno, "kind": "disallowed_marketing_slang", "text": line.strip()[:160]})

    # Also scan non-test target files for disallowed marketing slang
    seen_slang_files = set(public_doc_paths)
    for fp in target_files:
        if not fp.is_file() or _is_test_fixture_path(fp, root) or (fp.suffix.lower() != ".json" and _is_binary_file(fp)):
            continue
        rp = fp.resolve()
        if rp in seen_slang_files:
            continue
        seen_slang_files.add(rp)
        rel = _rel_display(rp, root)
        try:
            text = _scrub_text(rp)
        except (OSError, TypeError, ValueError, RecursionError, OverflowError):
            term_violations.append({"file": rel, "line": 0, "kind": "invalid_receipt_evidence"})
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if ALLOW_MARKER in line and rp.suffix.lower() != ".json":
                continue
            match = RE_DISALLOWED_MARKETING_SLANG.search(line)
            if match:
                term_violations.append({"file": rel, "line": lineno, "kind": "disallowed_marketing_slang", "text": match.group()})

    checks.append(
        {
            "id": "docs_terminology_hygiene",
            "status": "fail" if term_violations else "pass",
            "message": (
                f"Found {len(term_violations)} terminology hygiene violation(s)."
                if term_violations
                else "Docs & terminology hygiene clean (no legacy tier jargon, RedHatAI 'official' misattribution, or disallowed terms)."
            ),
            "fix": "Use Autotuning / Structural Search, 'Red Hat AI MXFP4 quantization', and '512 GB Mac Studio' terminology." if term_violations else "",
            "details": {"violations": term_violations[:50]} if term_violations else {},
        }
    )
    return checks


def check_cli_docs_contract(repo_root: Path) -> dict[str, Any]:
    """Enforce CLI <-> documentation subcommand and flag contract when CLI & docs are present."""
    if not ((repo_root / "cli" / "main.py").is_file() and (repo_root / "README.md").is_file()):
        return {
            "id": "cli_docs_contract",
            "status": "skipped",
            "message": "CLI <-> docs contract skipped (cli/main.py or README.md absent in repo root).",
        }
    if not (repo_root / "tests" / "test_cli_docs_contract.py").is_file():
        if (repo_root / "tests").is_dir():
            return {
                "id": "cli_docs_contract",
                "status": "fail",
                "message": "Missing required contract verifier tests/test_cli_docs_contract.py.",
                "fix": "Ensure tests/test_cli_docs_contract.py is present in the repository.",
            }
        return {
            "id": "cli_docs_contract",
            "status": "skipped",
            "message": "CLI <-> docs contract skipped (tests/ absent in repo root).",
        }
    from tests.test_cli_docs_contract import verify_cli_docs_contract

    violations = verify_cli_docs_contract(repo_root)
    if violations:
        return {
            "id": "cli_docs_contract",
            "status": "fail",
            "message": f"CLI <-> docs contract failed ({len(violations)} violation(s)).",
            "fix": "Run `python3 -m unittest tests.test_cli_docs_contract -v` and update docs or CLI flags.",
            "details": {"violations": violations[:50]},
        }
    return {
        "id": "cli_docs_contract",
        "status": "pass",
        "message": "CLI <-> docs contract passed (all subcommands documented and all fenced ./hybridafd commands parse cleanly).",
    }


def _verify_public_catalog_kernel_consistency(repo_root: Path) -> list[str]:
    """Self-contained public catalog/kernel/tuning/receipt consistency verifier (zero lab-only deps)."""
    violations: list[str] = []
    cat_path = repo_root / "models" / "catalog.json"
    cat_doc, err = _load_json_safe(cat_path)
    if err is not None or cat_doc is None:
        return [f"models/catalog.json invalid JSON: {err}"]

    kd = cat_doc.get("kernel_deps")
    if not isinstance(kd, dict) or not kd:
        return ["models/catalog.json missing non-empty 'kernel_deps' mapping."]

    from tools.affected_benchmarks import (
        get_all_registered_dep_files,
        validate_kernel_dep_roles,
        validate_observability_files,
    )

    violations.extend(validate_kernel_dep_roles(cat_doc))
    violations.extend(validate_observability_files(cat_doc, repo_root))

    registered: set[str] = set()
    try:
        registered = get_all_registered_dep_files(cat_doc)
    except ValueError as exc:
        violations.append(str(exc))
    for rel_s in sorted(registered):
        if not (repo_root / rel_s).is_file():
            violations.append(f"models/catalog.json registered dep missing file on disk: {rel_s}")

    tuning_dir = repo_root / "tuning"
    if tuning_dir.is_dir():
        defaults_files = sorted(tuning_dir.glob("defaults_*.json"))
        if not defaults_files:
            violations.append("tuning/: missing per-quant defaults_*.json tables.")
        for tp in sorted(tuning_dir.glob("*.json")):
            rel_t = tp.relative_to(repo_root).as_posix()
            # Public exports carry defaults_<q>.json alongside shaders unconditionally embedded by afd_moe_worker.zig.
            if (
                rel_t.startswith("tuning/defaults_")
                and rel_t.endswith(".json")
                and (q_emb := rel_t.removeprefix("tuning/defaults_").removesuffix(".json")) in ("nvfp4", "mxfp8", "fp8", "bf16")
                and q_emb not in kd
                and (repo_root / "metal" / "kernels" / f"{q_emb}_moe.metal").is_file()
            ):
                continue
            if rel_t not in registered:
                violations.append(f"Orphan tuning table not registered in models/catalog.json kernel_deps: {rel_t}")

    def _parse_ver(v: str) -> tuple[int, ...]:
        parts = []
        for p in str(v or "0.1.0").strip().lstrip("v").split("."):
            try:
                parts.append(int(p))
            except ValueError:
                parts.append(0)
        return tuple(parts)

    rel_ver = _parse_ver(str((cat_doc.get("release") or {}).get("version") or "0.1.0"))
    models = cat_doc.get("models")
    if not isinstance(models, list) or not models:
        violations.append("models/catalog.json must declare at least one model.")
    else:
        for m in models:
            if not isinstance(m, dict):
                continue
            slug = str(m.get("slug") or "<unknown>")
            is_active = (not bool(m.get("lab_only", False))) and (_parse_ver(str(m.get("public_release", "0.1.0"))) <= rel_ver)
            default_ctx = int(m.get("default_context") or 0)
            max_measured_prompt_tokens = 0
            for rrel in m.get("measured_receipts") or []:
                rp = repo_root / str(rrel)
                if not rp.is_file():
                    violations.append(f"models/catalog.json ({slug}): missing measured receipt {rrel}")
                    continue
                rec, rerr = _load_json_safe(rp)
                if rerr is not None or rec is None:
                    violations.append(f"{rrel}: invalid receipt JSON ({rerr})")
                    continue
                if rec.get("schema") != BENCHMARK_SCHEMA:
                    violations.append(f"{rrel}: expected schema {BENCHMARK_SCHEMA!r}, got {rec.get('schema')!r}")
                pstat = str(((rec.get("metrics") or {}).get("parity") or {}).get("status") or "").lower()
                if pstat != "exact":
                    violations.append(f"{rrel}: metrics.parity.status must be 'exact' (got {pstat!r})")
                mt_obj = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {}
                for cv in (mt_obj.get("context") or {}).values() if isinstance(mt_obj.get("context"), dict) else ():
                    if isinstance(cv, dict) and isinstance(cv.get("prompt_tokens"), (int, float)):
                        max_measured_prompt_tokens = max(max_measured_prompt_tokens, int(cv["prompt_tokens"]))
                for row in (mt_obj.get("long_context") or []) if isinstance(mt_obj.get("long_context"), list) else ():
                    if isinstance(row, dict) and isinstance(row.get("prompt_tokens"), (int, float)):
                        max_measured_prompt_tokens = max(max_measured_prompt_tokens, int(row["prompt_tokens"]))
            if is_active and default_ctx > 0:
                min_req = int(0.9 * default_ctx)
                if max_measured_prompt_tokens < min_req:
                    violations.append(
                        f"models/catalog.json ({slug}): active release model requires at least one measured receipt "
                        f"with prompt_tokens >= {min_req} (0.9 * default_context={default_ctx}); max found is {max_measured_prompt_tokens}."
                    )
    return violations


def check_catalog_kernel_consistency(repo_root: Path) -> dict[str, Any]:
    """Enforce bidirectional catalog, kernel, tuning, planner, and receipt consistency."""
    if not (
        (repo_root / "models" / "catalog.json").is_file()
        and (repo_root / "metal" / "kernels").is_dir()
        and (repo_root / "tuning").is_dir()
    ):
        return {
            "id": "catalog_kernel_consistency",
            "status": "skipped",
            "message": "Catalog/kernel consistency skipped (catalog, metal/kernels, or tuning absent in repo root).",
        }
    full_mode = (
        (repo_root / "tests" / "test_catalog_kernel_consistency.py").is_file()
        and (repo_root / "bench" / "gate5_roofline.py").is_file()
        and (repo_root / "dashboard" / "publish_tiles.py").is_file()
    )
    if full_mode:
        from tests.test_catalog_kernel_consistency import verify_catalog_kernel_consistency

        violations = verify_catalog_kernel_consistency(repo_root)
    else:
        violations = _verify_public_catalog_kernel_consistency(repo_root)
    if violations:
        return {
            "id": "catalog_kernel_consistency",
            "status": "fail",
            "message": f"Catalog/kernel/tuning consistency failed ({len(violations)} violation(s)).",
            "fix": "Resolve missing kernel_deps files, orphan tuning tables, or invalid catalog receipts in models/catalog.json.",
            "details": {"violations": violations[:50]},
        }
    return {
        "id": "catalog_kernel_consistency",
        "status": "pass",
        "message": (
            "Catalog/kernel/tuning/planner/receipt cross-consistency passed (zero orphans, all floors & tiers solvable)."
            if full_mode
            else "Public catalog/kernel_deps/tuning/receipt consistency passed (zero orphan tuning tables, all deps & receipts verified)."
        ),
    }


def check_package_isolation(repo_root: Path) -> dict[str, Any]:
    """Enforce zero HybridAFD/TensorFold coupling inside `packages/fabrictune/`."""
    if not (repo_root / "packages" / "fabrictune").is_dir():
        return {
            "id": "package_isolation",
            "status": "skipped",
            "message": "Package isolation check skipped (packages/fabrictune absent).",
        }
    if not (repo_root / "tests" / "test_package_isolation.py").is_file():
        return {
            "id": "package_isolation",
            "status": "fail",
            "message": "Missing required zero-coupling verifier tests/test_package_isolation.py.",
            "fix": "Ensure tests/test_package_isolation.py is present in the repository.",
        }
    from tests.test_package_isolation import verify_package_isolation

    violations = verify_package_isolation(repo_root)
    if violations:
        return {
            "id": "package_isolation",
            "status": "fail",
            "message": f"packages/fabrictune zero-coupling gate failed ({len(violations)} violation(s)).",
            "fix": "Remove all HybridAFD/TensorFold/AFD imports, includes, and identifiers from packages/fabrictune/.",
            "details": {"violations": violations[:50]},
        }
    return {
        "id": "package_isolation",
        "status": "pass",
        "message": "packages/fabrictune zero-coupling gate passed (0 AST/include/denylist violations).",
    }


def check_no_hardcoded_model_dims(repo_root: Path) -> dict[str, Any]:
    """Enforce zero hardcoded model dimensions in proto/, metal/, and cuda/."""
    if not ((repo_root / "proto").is_dir() or (repo_root / "metal").is_dir() or (repo_root / "cuda").is_dir()):
        return {
            "id": "no_hardcoded_model_dims",
            "status": "skipped",
            "message": "Anti-hardcode model dims check skipped (proto/, metal/, and cuda/ absent).",
        }
    if not (repo_root / "tests" / "test_no_hardcoded_model_dims.py").is_file():
        if (repo_root / "tests").is_dir():
            return {
                "id": "no_hardcoded_model_dims",
                "status": "fail",
                "message": "Missing required contract verifier tests/test_no_hardcoded_model_dims.py.",
                "fix": "Ensure tests/test_no_hardcoded_model_dims.py is present in the repository.",
            }
        return {
            "id": "no_hardcoded_model_dims",
            "status": "skipped",
            "message": "Anti-hardcode model dims check skipped (tests/ absent).",
        }
    from tests.test_no_hardcoded_model_dims import find_hardcoded_model_dim_violations

    violations = find_hardcoded_model_dim_violations(repo_root)
    if violations:
        return {
            "id": "no_hardcoded_model_dims",
            "status": "fail",
            "message": f"Hardcoded model dimensions detected ({len(violations)} violation(s)).",
            "fix": "Load model dimensions dynamically via ModelSpec / config.json / AFD_OP_MODEL_INFO / afd_get_model_dims().",
            "details": {"violations": violations[:50]},
        }
    return {
        "id": "no_hardcoded_model_dims",
        "status": "pass",
        "message": "Anti-hardcode gate passed (zero hardcoded model dimensions in proto/, metal/, cuda/).",
    }


def _extract_receipt_kfp(obj: dict[str, Any]) -> str | None:
    from tools.affected_benchmarks import extract_receipt_fingerprint

    return extract_receipt_fingerprint(obj)


def _extract_reverified_kfp(obj: dict[str, Any]) -> str | None:
    """Delegate structured parity_reverified_at_kernel_fingerprint parsing to tools.affected_benchmarks."""
    from tools.affected_benchmarks import extract_reverified_fingerprint

    fp, _ = extract_reverified_fingerprint(obj)
    return fp


def check_receipt_fingerprint_integrity(
    receipt_files: Sequence[Path],
    repo_root: Path,
    *,
    base_ref: str | None = None,
) -> dict[str, Any]:
    """Fail on receipt fingerprint self-contradictions or re-stamps without re-measurement."""
    if not receipt_files:
        return {
            "id": "receipt_fingerprint_integrity",
            "status": "skipped",
            "message": "No benchmark receipts in target scope.",
        }

    try:
        from tools.pr_receipt_diff import check_fingerprint_restamp
    except ImportError:
        return {
            "id": "receipt_fingerprint_integrity",
            "status": "fail",
            "message": "Cannot verify receipt history without the comparison module.",
            "fix": "Restore tools/pr_receipt_diff.py and its dependencies.",
        }

    ref = base_ref or "HEAD"
    if base_ref is not None:
        rev_proc = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if rev_proc.returncode != 0:
            return {
                "id": "receipt_fingerprint_integrity",
                "status": "fail",
                "message": f"Invalid explicit --base-ref {base_ref!r}: git rev-parse failed (fail-closed).",
                "fix": "Pass a valid commit/ref to --base-ref so baseline receipts can be verified.",
                "details": {"base_ref": base_ref, "stderr": rev_proc.stderr.strip()},
            }

    violations: list[dict[str, Any]] = []
    checked = 0
    for rp in receipt_files:
        obj, err = _load_json_safe(rp)
        rel = _rel_display(rp, repo_root)
        if err or obj is None:
            violations.append({"path": rel, "kind": "invalid_receipt_evidence"})
            continue
        if obj.get("schema") != BENCHMARK_SCHEMA:
            continue
        checked += 1

        # 1. Internal consistency across combined & split (numerics/performance) fingerprint fields
        from tools.affected_benchmarks import check_receipt_fingerprint_consistency

        for cons_err in check_receipt_fingerprint_consistency(obj):
            violations.append(
                {
                    "path": rel,
                    "kind": "self_contradiction",
                    "reason": cons_err,
                }
            )

        # 2. Re-stamp detection vs git base_ref (delegating to pr_receipt_diff.check_fingerprint_restamp)
        exists_in_base = subprocess.run(
            ["git", "ls-tree", "--name-only", ref, "--", rel],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if exists_in_base.returncode != 0 and base_ref is not None:
            violations.append(
                {
                    "path": rel,
                    "kind": "base_ref_read_error",
                    "reason": f"git ls-tree failed for {ref}:{rel}: {exists_in_base.stderr.strip()}",
                }
            )
        elif exists_in_base.returncode == 0 and exists_in_base.stdout.strip():
            show = subprocess.run(
                ["git", "show", f"{ref}:{rel}"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if show.returncode != 0:
                violations.append(
                    {
                        "path": rel,
                        "kind": "base_ref_read_error",
                        "reason": f"git show failed for {ref}:{rel}: {show.stderr.strip()}",
                    }
                )
            else:
                try:
                    base_obj = load_receipt(show.stdout)
                except (TypeError, ValueError, RecursionError, OverflowError):
                    base_obj = None
                if not isinstance(base_obj, dict):
                    violations.append({"path": rel, "kind": "invalid_base_receipt_evidence"})
                else:
                    restamp = check_fingerprint_restamp(obj, base_obj)
                    if restamp is not None:
                        restamp["path"] = rel
                        restamp["kind"] = "fingerprint_restamp"
                        violations.append(restamp)

    if violations:
        return {
            "id": "receipt_fingerprint_integrity",
            "status": "fail",
            "message": f"Receipt fingerprint integrity failed ({len(violations)} violation(s) across {checked} receipt(s)).",
            "fix": "Re-measure changed receipts at HEAD rather than re-stamping kernel_fingerprint, or keep original kernel_fingerprint and record parity re-verification separately.",
            "details": {"base_ref": ref, "violations": violations},
        }
    return {
        "id": "receipt_fingerprint_integrity",
        "status": "pass",
        "message": f"All {checked} target receipt(s) passed fingerprint integrity & anti-restamp checks (vs {ref}).",
    }


def _authoritative_anchor_paths(cat_data: dict[str, Any]) -> set[str]:
    """Return normalized repo-relative paths registered in `models/catalog.json['anchor_receipts']`
    unioned with optional `lab_anchor_receipts` (matching `load_authoritative_anchor_registry`)."""
    out: set[str] = set()
    for key in ("anchor_receipts", "lab_anchor_receipts"):
        raw = cat_data.get(key)
        if isinstance(raw, dict):
            for vals in raw.values():
                if isinstance(vals, list):
                    for item in vals:
                        if isinstance(item, str) and item.strip():
                            out.add(item.strip().replace("\\", "/").lstrip("./"))
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    out.add(item.strip().replace("\\", "/").lstrip("./"))
    return out


def check_kernel_receipt_staleness(
    affected_benchmarks: dict[str, Any] | None,
    repo_root: Path,
    *,
    allow_stale_receipts: bool = False,
) -> dict[str, Any]:
    """Two-tier kernel receipt staleness gate enforcing §6.3 split-fingerprint & anchor rules."""
    env_waive = os.environ.get("HYBRIDAFD_ALLOW_STALE_RECEIPTS", "").strip().lower() in {"1", "true", "yes"}
    waived = bool(allow_stale_receipts or env_waive)

    if affected_benchmarks is None:
        return {
            "id": "kernel_receipt_staleness",
            "status": "skipped",
            "message": "Kernel receipt staleness check skipped (affected_benchmarks scope unavailable).",
        }

    affected_receipts = affected_benchmarks.get("affected_receipts") or []
    affected_baselines = affected_benchmarks.get("affected_baselines") or []
    all_affected_items = list(affected_receipts) + list(affected_baselines)
    fingerprints = affected_benchmarks.get("fingerprints") or {}
    if not all_affected_items:
        return {
            "id": "kernel_receipt_staleness",
            "status": "pass",
            "message": "No benchmark receipts or standalone baselines affected by changed kernel/tuning files.",
            "details": {"stale_receipts": [], "blocking_perf_drift_anchors": [], "waived": waived},
        }

    from tools.affected_benchmarks import (
        load_catalog_data,
        verify_receipt_collection,
    )

    cat_data = load_catalog_data(repo_root=repo_root)
    anchor_set = _authoritative_anchor_paths(cat_data)
    demoted_roles = list((affected_benchmarks.get("catalog_dep_changes") or {}).get("demoted_roles") or [])

    # Identify receipts belonging exclusively to `lab_only: true` future-release models.
    public_model_receipts: set[str] = set()
    lab_only_model_receipts: set[str] = set()
    for m in cat_data.get("models") or []:
        if not isinstance(m, dict):
            continue
        bucket = lab_only_model_receipts if bool(m.get("lab_only", False)) else public_model_receipts
        for rpath in m.get("measured_receipts") or []:
            if isinstance(rpath, str) and rpath.strip():
                bucket.add(rpath.strip().replace("\\", "/").lstrip("./"))
    for vals in (cat_data.get("lab_anchor_receipts") or {}).values() if isinstance(cat_data.get("lab_anchor_receipts"), dict) else []:
        if isinstance(vals, list):
            for rpath in vals:
                if isinstance(rpath, str) and rpath.strip():
                    lab_only_model_receipts.add(rpath.strip().replace("\\", "/").lstrip("./"))
    lab_only_exclusive = lab_only_model_receipts - public_model_receipts
    changed_norm = {
        str(p).strip().replace("\\", "/").lstrip("./")
        for p in (affected_benchmarks.get("changed_files") or [])
        if str(p).strip()
    }
    catalog_only_edit = bool(changed_norm) and changed_norm == {"models/catalog.json"}
    skipped_lab_only: list[str] = []

    # Build collection for canonical verify_receipt_collection(): include all affected receipts/baselines
    # PLUS all existing authoritative anchors/baselines on disk so fresh clearing siblings are visible.
    affected_rel_map: dict[str, dict[str, Any]] = {}
    collection_records: list[tuple[str, dict[str, Any]]] = []
    loaded_rels: set[str] = set()
    valid_schemas = {BENCHMARK_SCHEMA, STANDALONE_BASELINE_SCHEMA}

    for item in all_affected_items:
        rel = str(item.get("path") or "").strip().lstrip("./")
        if not rel or rel in loaded_rels:
            continue
        if catalog_only_edit and rel in lab_only_exclusive:
            skipped_lab_only.append(rel)
            continue
        rp = repo_root / rel
        obj, err = _load_json_safe(rp)
        if err or obj is None or obj.get("schema") not in valid_schemas:
            continue
        loaded_rels.add(rel)
        affected_rel_map[rel] = item
        collection_records.append((rel, obj))

    # Load all other receipts/baselines on disk (anchors & siblings) as potential fresh clearing pool
    extra_dirs = [repo_root / "benchmarks" / "receipts", repo_root / "benchmarks" / "baselines"]
    extra_paths: list[Path] = [repo_root / a for a in sorted(anchor_set)]
    for ed in extra_dirs:
        if ed.is_dir():
            extra_paths.extend(sorted(ed.glob("*.json")))
    for ep in extra_paths:
        if not ep.is_file():
            continue
        try:
            erel = ep.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            continue
        if erel in loaded_rels:
            continue
        eobj, eerr = _load_json_safe(ep)
        if eerr or eobj is None or eobj.get("schema") not in valid_schemas:
            continue
        loaded_rels.add(erel)
        collection_records.append((erel, eobj))

    col = verify_receipt_collection(
        collection_records,
        repo_root=repo_root,
        catalog_data=cat_data,
        anchor_paths=anchor_set,
        demoted_roles=demoted_roles,
    )

    checked_v1 = len(affected_rel_map)
    stale: list[dict[str, Any]] = []
    blocking_perf_anchors: list[dict[str, Any]] = []
    perf_drift: list[dict[str, Any]] = []

    def _entry_from_col(citem: dict[str, Any]) -> dict[str, Any]:
        rel = citem["path"]
        ver = citem.get("ver") or {}
        aff_item = affected_rel_map.get(rel) or {}
        eff_quant = str(citem.get("quant") or aff_item.get("quant") or "")
        current = str(ver.get("expected_short_fingerprint") or fingerprints.get(eff_quant) or "")
        chips_list = sorted(str(c) for c in (citem.get("chips") or []) if str(c).strip())
        return {
            "path": rel,
            "quant": eff_quant,
            "model_family": citem.get("model_family"),
            "model_slug": citem.get("model_slug"),
            "mode": citem.get("mode"),
            "chips": chips_list,
            "host_class": ",".join(chips_list) or "unknown",
            "anchor": bool(citem.get("anchor", False)),
            "host_class_anchor_verified": bool(citem.get("cleared_by")),
            "cleared_by": citem.get("cleared_by"),
            "status": citem.get("status") or "stale",
            "drift_class": ver.get("drift_class") or "unknown",
            "diff_change_class": aff_item.get("change_class") or affected_benchmarks.get("change_class"),
            "legacy_fingerprint": bool(ver.get("legacy_fingerprint", True)),
            "recorded_fingerprint": ver.get("recorded_fingerprint") or "(missing)",
            "current_fingerprint": current,
            "recorded_numerics_fingerprint": ver.get("recorded_numerics_fingerprint"),
            "current_numerics_fingerprint": ver.get("expected_short_numerics_fingerprint"),
            "recorded_performance_fingerprint": ver.get("recorded_performance_fingerprint"),
            "current_performance_fingerprint": ver.get("expected_short_performance_fingerprint"),
            "error": citem.get("error"),
        }

    for citem in col.get("hard_failures") or []:
        if citem["path"] in affected_rel_map:
            stale.append(_entry_from_col(citem))
    for citem in col.get("blocking_perf_drift") or []:
        if citem["path"] in affected_rel_map:
            blocking_perf_anchors.append(_entry_from_col(citem))
    for citem in col.get("cleared_perf_drift") or []:
        if citem["path"] in affected_rel_map:
            perf_drift.append(_entry_from_col(citem))

    if not stale and not blocking_perf_anchors:
        if perf_drift:
            return {
                "id": "kernel_receipt_staleness",
                "status": "warn",
                "message": (
                    f"{len(perf_drift)} affected receipt(s)/baseline(s) have Class E performance_only_drift "
                    f"cleared by >=1 fresh receipt in the exact same (quant, mode, engine_class, chips, model)."
                ),
                "fix": (
                    "Optional: refresh carried-forward Class E receipts on next sweep "
                    "(numerics_fingerprint matches and same-model clearing receipt is fresh)."
                ),
                "details": {
                    "checked_receipts": checked_v1,
                    "change_class": affected_benchmarks.get("change_class"),
                    "stale_receipts": [],
                    "blocking_perf_drift_anchors": [],
                    "performance_only_drift_receipts": perf_drift,
                    "waived": waived,
                },
            }
        return {
            "id": "kernel_receipt_staleness",
            "status": "pass",
            "message": f"All {checked_v1} affected benchmark receipt(s)/baseline(s) match current kernel_fingerprint(s).",
            "details": {
                "checked_receipts": checked_v1,
                "change_class": affected_benchmarks.get("change_class"),
                "stale_receipts": [],
                "blocking_perf_drift_anchors": [],
                "performance_only_drift_receipts": [],
                "waived": waived,
            },
        }

    msg_parts: list[str] = []
    if stale:
        msg_parts.append(f"{len(stale)} affected receipt(s)/baseline(s) failed fingerprint/demotion verification")
    if blocking_perf_anchors:
        msg_parts.append(
            f"{len(blocking_perf_anchors)} affected receipt(s)/baseline(s) have uncleared Class E performance_only_drift "
            f"with no fresh clearing receipt in their exact (quant, mode, engine_class, chips, model)"
        )
    summary_msg = "; ".join(msg_parts)

    if waived:
        return {
            "id": "kernel_receipt_staleness",
            "status": "warn",
            "message": (
                f"{summary_msg} (waived via "
                f"{'--allow-stale-receipts' if allow_stale_receipts else 'HYBRIDAFD_ALLOW_STALE_RECEIPTS=1'})."
            ),
            "fix": "Refresh affected receipts / re-verify one anchor per host class before release.",
            "details": {
                "change_class": affected_benchmarks.get("change_class"),
                "stale_receipts": stale,
                "blocking_perf_drift_anchors": blocking_perf_anchors,
                "performance_only_drift_receipts": perf_drift,
                "waived": True,
            },
        }

    return {
        "id": "kernel_receipt_staleness",
        "status": "fail",
        "message": f"{summary_msg} after kernel/tuning edit.",
        "fix": (
            "Re-certify stale numerics receipts and re-verify goldens + at least one authoritative anchor "
            "per affected (quant, host_class) for Class E performance drift, or waive with "
            "`--allow-stale-receipts` / `HYBRIDAFD_ALLOW_STALE_RECEIPTS=1` (PR label `receipt-refresh-deferred`)."
        ),
        "details": {
            "change_class": affected_benchmarks.get("change_class"),
            "stale_receipts": stale,
            "blocking_perf_drift_anchors": blocking_perf_anchors,
            "performance_only_drift_receipts": perf_drift,
            "waived": False,
        },
    }


def check_receipt_lane(
    receipt_files: Sequence[Path],
    repo_root: Path,
    *,
    require_real: bool = False,
    check_tiles: bool = True,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Lane 1 verification: validate_receipt --strict, gate5_roofline, real-hardware SIM guard, publish_tiles."""
    checks: list[dict[str, Any]] = []
    validator = repo_root / "dashboard" / "validate_receipt.py"
    gate5 = repo_root / "bench" / "gate5_roofline.py"

    if not receipt_files:
        checks.append(
            {
                "id": "receipt_presence",
                "status": "fail",
                "message": "No benchmark receipt JSON files found for receipt lane.",
                "fix": "Pass receipt path(s) via `--files benchmarks/receipts/<slug>.json`.",
            }
        )
        return checks

    for rpath in receipt_files:
        rel = _rel_display(rpath, repo_root)
        obj, err = _load_json_safe(rpath)
        if err or obj is None:
            checks.append(
                {
                    "id": f"receipt_schema:{rpath.name}",
                    "status": "fail",
                    "message": f"{rel}: invalid JSON ({err}).",
                    "fix": f"Provide a valid `{BENCHMARK_SCHEMA}` JSON receipt.",
                }
            )
            continue

        if _is_legacy_non_v1_receipt(rpath, obj):
            checks.append(
                {
                    "id": f"receipt_legacy:{rpath.name}",
                    "status": "skipped_legacy",
                    "message": f"{rel}: allowlisted schema-less probe file (skipped strict receipt check).",
                    "details": {"file": rel},
                }
            )
            continue

        is_anchor = _is_anchor_receipt(obj, rpath, repo_root)
        is_standalone = obj.get("schema") == STANDALONE_BASELINE_SCHEMA

        # Reject any non-standalone schema placed under benchmarks/baselines/ (never skip strict checks by path!)
        if _is_under_baselines_dir(rpath) and not is_standalone:
            checks.append(
                {
                    "id": f"baseline_schema:{rpath.name}",
                    "status": "fail",
                    "message": (
                        f"{rel}: file under benchmarks/baselines/ must declare "
                        f"schema={STANDALONE_BASELINE_SCHEMA!r} (got {obj.get('schema')!r})."
                    ),
                    "fix": (
                        f"Move hybrid receipts to benchmarks/receipts/ or set schema={STANDALONE_BASELINE_SCHEMA!r} "
                        "for standalone baselines."
                    ),
                }
            )

        # 1a. Tier 0 fail-closed receipt & standalone-baseline validator (bench/validate_receipts.py)
        tier0_val = repo_root / "bench" / "validate_receipts.py"
        if tier0_val.is_file():
            proc = run_fn(
                [sys.executable, str(tier0_val), str(rpath), "--json"],
                cwd=str(repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                t0_status = "pass"
                t0_msg = f"{rel}: Tier 0 fail-closed validator passed."
                t0_fix = ""
            elif proc.returncode == 2 and _published_clock_warnings(repo_root, proc.stdout, [rel]):
                t0_status = "pass"
                t0_msg = f"{rel} retains reviewed timing warnings in docs/BENCHMARK_FINDINGS.md."
                t0_fix = ""
            elif proc.returncode == 2:
                # Any other warning still blocks preflight on anchor receipts.
                t0_status = "fail" if is_anchor else "warn"
                t0_msg = (
                    f"{rel}: Tier 0 anchor receipt soft warning (exit 2) blocks preflight."
                    if is_anchor
                    else f"{rel}: Tier 0 non-anchor receipt soft warning (exit 2)."
                )
                t0_fix = (
                    "Resolve soft warnings on anchor receipts (exit code 2 blocks preflight on anchors)."
                    if is_anchor
                    else ""
                )
            else:
                t0_status = "fail"
                t0_msg = f"{rel}: Tier 0 fail-closed validator failed (exit {proc.returncode})."
                t0_fix = f"Run `python3 bench/validate_receipts.py {rel}` and resolve all Tier 0 failures."
            checks.append(
                {
                    "id": f"tier0_validate_receipt:{rpath.name}",
                    "status": t0_status,
                    "message": t0_msg,
                    "fix": t0_fix,
                    "details": {
                        "anchor": is_anchor,
                        "mode": "standalone" if is_standalone else "hybrid",
                        "exit_code": proc.returncode,
                        "output": (proc.stdout + "\n" + proc.stderr).strip()[:2000],
                    },
                }
            )

        # 1b. Strict dashboard schema validation (hybrid receipts)
        if not is_standalone:
            if validator.is_file():
                proc = run_fn(
                    [sys.executable, str(validator), "--strict", str(rpath)],
                    cwd=str(repo_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                checks.append(
                    {
                        "id": f"validate_receipt:{rpath.name}",
                        "status": "pass" if proc.returncode == 0 else "fail",
                        "message": (
                            f"{rel}: validate_receipt.py --strict passed."
                            if proc.returncode == 0
                            else f"{rel}: validate_receipt.py --strict failed."
                        ),
                        "fix": "" if proc.returncode == 0 else "Fix schema errors against dashboard/SCHEMA.md.",
                        "details": {"output": (proc.stdout + "\n" + proc.stderr).strip()[:2000]},
                    }
                )
            else:
                errs = _basic_receipt_errors(obj)
                checks.append(
                    {
                        "id": f"validate_receipt:{rpath.name}",
                        "status": "fail" if errs else "pass",
                        "message": f"{rel}: {'; '.join(errs)}" if errs else f"{rel}: {BENCHMARK_SCHEMA} schema OK.",
                        "fix": "Fix missing required receipt fields." if errs else "",
                    }
                )

        # 2. Gate 5 roofline verification (bench/gate5_roofline.py if present, else inline memory/roofline guard)
        if not is_standalone and gate5.is_file():
            g5_cmd = [sys.executable, str(gate5), "--receipt", str(rpath)]
            receipts_dir = repo_root / "benchmarks" / "receipts"
            if receipts_dir.is_dir() and rpath.parent.resolve() == receipts_dir.resolve():
                g5_cmd.extend(["--receipts-dir", str(receipts_dir)])
            proc = run_fn(
                g5_cmd,
                cwd=str(repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            # Gate 5 exit codes: 0 = pass, 2 = soft warn (BLOCKS preflight on anchors, non-blocking on non-anchors), 1 = hard fail
            if proc.returncode == 0:
                status = "pass"
                g5_msg = f"{rel}: Empirical roofline PASS (exit 0)."
                g5_fix = ""
            elif proc.returncode == 2:
                status = "fail" if is_anchor else "warn"
                g5_msg = (
                    f"{rel}: Empirical roofline anchor soft warning (exit 2) blocks preflight."
                    if is_anchor
                    else f"{rel}: Empirical roofline non-anchor WARN (exit 2)."
                )
                g5_fix = (
                    "Resolve Gate 5 soft warnings on anchor receipts (exit code 2 blocks preflight on anchors)."
                    if is_anchor
                    else ""
                )
            else:
                status = "fail"
                g5_msg = f"{rel}: Empirical roofline FAIL (exit {proc.returncode})."
                g5_fix = "Resolve hard roofline pathology (swap_mb, reserve_overflows, DVFS droop, or simulated cap)."
            checks.append(
                {
                    "id": f"gate5_roofline:{rpath.name}",
                    "status": status,
                    "message": g5_msg,
                    "fix": g5_fix,
                    "details": {
                        "anchor": is_anchor,
                        "exit_code": proc.returncode,
                        "output": (proc.stdout + "\n" + proc.stderr).strip()[:2000],
                    },
                }
            )
        elif not is_standalone:
            mt = obj.get("metrics") or {}
            mem = mt.get("memory") or {}
            rf = mt.get("roofline") or {}
            g5_errs: list[str] = []
            if mem.get("swap_mb") is not None and float(mem["swap_mb"]) > 0.0:
                g5_errs.append(f"swap_mb={mem['swap_mb']} > 0")
            if mem.get("reserve_overflows") is not None and int(mem["reserve_overflows"]) > 0:
                g5_errs.append(f"reserve_overflows={mem['reserve_overflows']} > 0")
            if isinstance(rf, dict) and rf.get("status") == "fail":
                g5_errs.append("metrics.roofline.status == 'fail'")
            checks.append(
                {
                    "id": f"gate5_roofline:{rpath.name}",
                    "status": "fail" if g5_errs else "pass",
                    "message": (
                        f"{rel}: Roofline check failed ({'; '.join(g5_errs)})."
                        if g5_errs
                        else f"{rel}: Roofline memory & invariants OK (inline check used)."
                    ),
                    "fix": "Ensure swap_mb == 0, reserve_overflows == 0, and roofline.status != 'fail'." if g5_errs else "",
                }
            )

        # 3. Real-hardware check: reject simulated receipts for SIM replacements or real-hardware submissions
        sim_flag = is_simulated_receipt(obj)
        tags_lower = {str(t).lower() for t in (obj.get("tags") or [])}
        sim_predecessor = _find_existing_sim_predecessor(obj, rpath, repo_root)
        claims_real = (
            require_real
            or sim_predecessor is not None
            or bool(tags_lower & {"replaces-sim", "real", "real-hardware"})
            or (
                "sim" not in rpath.name.lower()
                and isinstance((obj.get("rig") or {}).get("simulated"), bool)
                and (obj.get("rig") or {}).get("simulated") is True
            )
        )
        if sim_flag and claims_real:
            reason = (
                f"replaces existing SIM receipt {_rel_display(sim_predecessor, repo_root)}"
                if sim_predecessor is not None
                else "submitted as real-hardware replacement"
            )
            checks.append(
                {
                    "id": f"real_hardware_check:{rpath.name}",
                    "status": "fail",
                    "message": f"{rel}: simulated receipt rejected ({reason}); real-hardware receipts must have rig.simulated == false.",
                    "fix": "Run the benchmark on actual target hardware with `rig.simulated: false` (or omit `rig.simulated`).",
                    "details": {
                        "simulated": True,
                        "sim_predecessor": _rel_display(sim_predecessor, repo_root) if sim_predecessor else None,
                    },
                }
            )
        else:
            checks.append(
                {
                    "id": f"real_hardware_check:{rpath.name}",
                    "status": "pass",
                    "message": (
                        f"{rel}: real hardware verified (rig.simulated == false)."
                        if not sim_flag
                        else f"{rel}: explicitly tagged simulated receipt (no SIM replacement conflict)."
                    ),
                    "details": {"simulated": sim_flag},
                }
            )

    if check_tiles:
        checks.append(check_publish_tiles(repo_root, run_fn=run_fn))

    return checks


def validate_parity_cost_proof(obj: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify 3-way `--bench-parity-cost` proof fields exist and pass CUDA-exact parity."""
    errors: list[str] = []
    mt = obj.get("metrics") if isinstance(obj.get("metrics"), dict) else {}
    rf = mt.get("roofline") if isinstance(mt.get("roofline"), dict) else {}
    ef = rf.get("empirical_floors") if isinstance(rf.get("empirical_floors"), dict) else {}

    # Accept a v2 receipt (`metrics.roofline.empirical_floors.batch_points` or
    # `metrics.roofline.parity_cost_probe.<probe>.batches`) or standalone proof JSON.
    batch_points = ef.get("batch_points")
    if not isinstance(batch_points, list):
        pcp = rf.get("parity_cost_probe")
        if isinstance(pcp, dict):
            collected_pts: list[dict[str, Any]] = []
            for pv in pcp.values():
                if isinstance(pv, dict) and isinstance(pv.get("batches"), list):
                    for bp in pv["batches"]:
                        if isinstance(bp, dict):
                            # `parity_cost_probe` measures relaxed-vs-exact divergence in
                            # exact_bf16_pct/max_abs_diff; production parity is gated by metrics.parity.status.
                            collected_pts.append(
                                {
                                    "batch": bp.get("batch", bp.get("B")),
                                    "t_mem_copy_us": bp.get("t_mem_copy_us"),
                                    "t_relaxed_us": bp.get("t_relaxed_us"),
                                    "t_exact_us": bp.get("t_exact_us"),
                                }
                            )
            if collected_pts:
                batch_points = collected_pts
    if not isinstance(batch_points, list):
        batch_points = obj.get("batch_points") or obj.get("points")

    if not isinstance(batch_points, list) or not batch_points:
        errors.append("Missing non-empty 3-way `--bench-parity-cost` `batch_points` array.")
        return False, errors, {"batch_points": 0}

    if obj.get("fingerprint_schema") == 2 or obj.get("mode") == "bench-parity-cost":
        from bench.regression_budget import paired_probe_errors

        errors.extend(paired_probe_errors(batch_points))
        if obj.get("mode") == "bench-parity-cost" and obj.get("all_parity_ok") is not True:
            errors.append("Missing or failed all_parity_ok from the offline probe.")

    valid_points = 0
    for idx, pt in enumerate(batch_points):
        if not isinstance(pt, dict):
            errors.append(f"batch_points[{idx}] must be an object.")
            continue
        batch = pt.get("batch")
        if not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0:
            errors.append(f"batch_points[{idx}].batch must be a positive integer.")
        missing_timings = [
            f
            for f in ("t_mem_copy_us", "t_relaxed_us", "t_exact_us")
            if isinstance(pt.get(f), bool)
            or not isinstance(pt.get(f), (int, float))
            or float(pt[f]) <= 0.0
        ]
        if missing_timings:
            errors.append(
                f"batch_points[{idx}] missing positive 3-way timing field(s): {', '.join(missing_timings)}."
            )
        else:
            valid_points += 1

        if pt.get("parity_pass") is False or pt.get("exact_parity") is False:
            errors.append(f"batch_points[{idx}] explicitly failed CUDA-exact parity.")
        if pt.get("exact_bf16_pct") is not None:
            if isinstance(pt["exact_bf16_pct"], bool) or not isinstance(pt["exact_bf16_pct"], (int, float)):
                errors.append(f"batch_points[{idx}].exact_bf16_pct must be numeric.")
            elif float(pt["exact_bf16_pct"]) < 90.0:
                errors.append(
                    f"batch_points[{idx}].exact_bf16_pct={pt['exact_bf16_pct']} < 90.0% (relaxed-math regression)."
                )
        if pt.get("max_abs_diff") is not None:
            if isinstance(pt["max_abs_diff"], bool) or not isinstance(pt["max_abs_diff"], (int, float)):
                errors.append(f"batch_points[{idx}].max_abs_diff must be numeric.")
            elif float(pt["max_abs_diff"]) < 0.0 or float(pt["max_abs_diff"]) > 0.05:
                errors.append(
                    f"batch_points[{idx}].max_abs_diff={pt['max_abs_diff']} exceeds CUDA-exact tolerance (<= 0.05)."
                )

    # Check receipt/proof-level parity status (prevent silent relaxed-math regression)
    parity = mt.get("parity") if isinstance(mt.get("parity"), dict) else obj.get("parity")
    parity_status = None
    if isinstance(parity, dict):
        parity_status = str(parity.get("status") or "").strip().lower()
        if parity_status != "exact":
            errors.append(
                f"parity.status must be 'exact' (got {parity.get('status')!r}); silent relaxed-math regression rejected."
            )
    if obj.get("exact_parity") is False or obj.get("parity_pass") is False:
        errors.append("Proof artifact reports exact_parity=false.")
    if isinstance(rf, dict) and rf.get("status") == "fail":
        errors.append("metrics.roofline.status is 'fail'.")

    summary = {
        "batch_points": len(batch_points),
        "valid_3way_points": valid_points,
        "parity_status": parity_status or ("exact" if not errors else "invalid"),
    }
    return len(errors) == 0, errors, summary


def check_profile_lane(
    repo_root: Path,
    receipt_files: Sequence[Path],
    *,
    model_slugs: Sequence[str] | None = None,
    require_real: bool = False,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Lane 2 verification: Lane 1 checks + catalog schema validation + dry-run `./hybridafd plan`."""
    checks: list[dict[str, Any]] = []
    if receipt_files:
        checks.extend(
            check_receipt_lane(receipt_files, repo_root, require_real=require_real, check_tiles=True, run_fn=run_fn)
        )
    else:
        checks.append(check_publish_tiles(repo_root, run_fn=run_fn))

    cat_path = repo_root / "models" / "catalog.json"
    if not cat_path.is_file():
        checks.append(
            {
                "id": "catalog_schema",
                "status": "fail",
                "message": "models/catalog.json not found.",
                "fix": f"Ensure models/catalog.json exists and follows {CATALOG_SCHEMA}.",
            }
        )
        return checks

    from cli.catalog import Catalog, CatalogValidationError

    try:
        catalog = Catalog.load(cat_path)
    except (CatalogValidationError, ValueError, json.JSONDecodeError) as exc:
        checks.append(
            {
                "id": "catalog_schema",
                "status": "fail",
                "message": f"models/catalog.json failed strict schema validation: {exc}",
                "fix": "Fix schema errors in models/catalog.json (`cli/catalog.py`).",
            }
        )
        return checks

    checks.append(
        {
            "id": "catalog_schema",
            "status": "pass",
            "message": f"models/catalog.json schema valid ({len(catalog.models)} model(s)).",
            "details": {"models": catalog.slugs()},
        }
    )

    # Dry-run `./hybridafd plan --model <slug> ... --json`
    slugs_to_check = list(model_slugs) if model_slugs else catalog.slugs()
    plan_failures: list[dict[str, Any]] = []
    cli_bin = repo_root / "hybridafd"

    for slug in slugs_to_check:
        try:
            model = catalog.get_model(slug)
        except Exception as exc:
            plan_failures.append({"slug": slug, "error": str(exc)})
            continue
        min_rtx = float(model["min_rtx_gib"])
        if min_rtx > 96.0:
            rtx_gpus = 2
            rtx_vram = max(min_rtx + 32.0, 192.0)
        else:
            rtx_gpus = 1
            rtx_vram = max(min_rtx + 32.0, 96.0)
        mac_ram = max(float(model["min_mac_gib"]) + 64.0, 512.0)
        arch = str(model["cuda_targets"][0])

        plan_args = [
            "plan",
            "--model",
            slug,
            "--vram",
            str(rtx_vram),
            "--gpus",
            str(rtx_gpus),
            "--gpu-arch",
            arch,
            "--mac-ram",
            str(mac_ram),
            "--json",
        ]
        if cli_bin.is_file():
            proc = run_fn(
                [sys.executable, str(cli_bin), *plan_args],
                cwd=str(repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                plan_failures.append({"slug": slug, "error": (proc.stdout + proc.stderr).strip()[:500]})
            else:
                try:
                    parsed = json.loads(proc.stdout)
                    sel_slug = (parsed.get("selected") or {}).get("model")
                    if not parsed.get("ok") or sel_slug != slug:
                        plan_failures.append({"slug": slug, "error": f"Unexpected plan output (selected={sel_slug!r})"})
                except json.JSONDecodeError as exc:
                    plan_failures.append({"slug": slug, "error": f"Invalid JSON: {exc}"})
        else:
            import contextlib
            import io
            from cli.main import main as cli_main

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                code = cli_main(plan_args)
            if code != 0:
                plan_failures.append({"slug": slug, "error": (out_buf.getvalue() + err_buf.getvalue()).strip()[:500]})
            else:
                try:
                    parsed = json.loads(out_buf.getvalue())
                    sel_slug = (parsed.get("selected") or {}).get("model")
                    if not parsed.get("ok") or sel_slug != slug:
                        plan_failures.append({"slug": slug, "error": f"Unexpected plan output (selected={sel_slug!r})"})
                except json.JSONDecodeError as exc:
                    plan_failures.append({"slug": slug, "error": f"Invalid JSON: {exc}"})

    if plan_failures:
        checks.append(
            {
                "id": "catalog_plan_dry_run",
                "status": "fail",
                "message": f"./hybridafd plan dry-run failed for {len(plan_failures)} model(s).",
                "fix": "Inspect memory floors/placement fields in models/catalog.json for the failing slug(s).",
                "details": {"failures": plan_failures},
            }
        )
    else:
        checks.append(
            {
                "id": "catalog_plan_dry_run",
                "status": "pass",
                "message": f"./hybridafd plan --json dry-run passed for {len(slugs_to_check)} model(s).",
                "details": {"slugs": slugs_to_check},
            }
        )
    return checks


def check_kernel_tuning_contract(repo_root: Path) -> dict[str, Any]:
    """Enforce Metal/CUDA kernel autotuning architectural contract when kernel trees are present."""
    if not (
        (repo_root / "metal").is_dir()
        and (repo_root / "cuda").is_dir()
        and (repo_root / "tuning").is_dir()
    ):
        return {
            "id": "kernel_tuning_contract",
            "status": "skipped",
            "message": "Kernel autotuning contract skipped (metal/, cuda/, or tuning/ absent in repo root).",
        }
    if not any((repo_root / "tuning").glob("defaults_*.json")):
        return {
            "id": "kernel_tuning_contract",
            "status": "fail",
            "message": "Missing per-quant tuning/defaults_*.json tables in tuning/.",
            "fix": "Ensure per-quant tuning/defaults_<quant>.json files exist in tuning/.",
        }
    if not (repo_root / "tests" / "test_kernel_tuning_contract.py").is_file():
        if (repo_root / "tests").is_dir():
            return {
                "id": "kernel_tuning_contract",
                "status": "fail",
                "message": "Missing required contract verifier tests/test_kernel_tuning_contract.py.",
                "fix": "Ensure tests/test_kernel_tuning_contract.py is present in the repository.",
            }
        return {
            "id": "kernel_tuning_contract",
            "status": "skipped",
            "message": "Kernel autotuning contract skipped (tests/ absent in repo root).",
        }

    from tests.test_kernel_tuning_contract import verify_kernel_tuning_contract

    violations = verify_kernel_tuning_contract(repo_root)
    if violations:
        return {
            "id": "kernel_tuning_contract",
            "status": "fail",
            "message": f"Kernel autotuning architectural contract failed ({len(violations)} violation(s)).",
            "fix": "Run `python3 -m unittest tests.test_kernel_tuning_contract -v` and wire every Metal/CUDA kernel through autotuning (or add `// hybridafd:no-autotune (<reason>)`).",
            "details": {"violations": violations},
        }
    return {
        "id": "kernel_tuning_contract",
        "status": "pass",
        "message": "Kernel autotuning architectural contract passed (Metal shaders/workers + CUDA dispatch/table coverage).",
    }


def check_tensorfold_pin(
    repo_root: Path,
    *,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Verify third_party/TENSORFOLD_PIN matches the gitlink and checked-out submodule HEAD."""
    pin_path = repo_root / "third_party" / "TENSORFOLD_PIN"
    gitmodules = repo_root / ".gitmodules"
    expects_tf = gitmodules.is_file() and "third_party/tensorfold" in gitmodules.read_text(encoding="utf-8", errors="replace")
    if not pin_path.is_file():
        if expects_tf:
            return {
                "id": "tensorfold_pin",
                "status": "fail",
                "message": "Missing third_party/TENSORFOLD_PIN while .gitmodules tracks third_party/tensorfold.",
                "fix": "Write the exact 40-char TensorFold commit SHA to third_party/TENSORFOLD_PIN.",
            }
        return {
            "id": "tensorfold_pin",
            "status": "skipped",
            "message": "TensorFold pin check skipped (no third_party/TENSORFOLD_PIN or submodule).",
        }

    pin_sha = pin_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", pin_sha):
        return {
            "id": "tensorfold_pin",
            "status": "fail",
            "message": f"Invalid 40-hex commit SHA in third_party/TENSORFOLD_PIN: {pin_sha!r}.",
            "fix": "Write the exact 40-character lowercase hex commit SHA to third_party/TENSORFOLD_PIN.",
        }

    root_real = repo_root.resolve()
    # 1. Verify superproject gitlink (ls-tree HEAD) when repo_root is a git toplevel
    top_proc = run_fn(
        ["git", "-c", "safe.directory=*", "-C", str(repo_root), "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if top_proc.returncode == 0 and top_proc.stdout.strip():
        top_real = Path(top_proc.stdout.strip()).resolve()
        if top_real == root_real:
            ls_proc = run_fn(
                ["git", "-c", "safe.directory=*", "-C", str(repo_root), "ls-tree", "HEAD", "third_party/tensorfold"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            parts = ls_proc.stdout.strip().split() if ls_proc.returncode == 0 else []
            if len(parts) >= 3 and parts[1] == "commit":
                gitlink_sha = parts[2]
                if gitlink_sha != pin_sha:
                    return {
                        "id": "tensorfold_pin",
                        "status": "fail",
                        "message": (
                            f"Superproject gitlink HEAD third_party/tensorfold ({gitlink_sha}) "
                            f"!= third_party/TENSORFOLD_PIN ({pin_sha})."
                        ),
                        "fix": "Commit the updated third_party/tensorfold gitlink and third_party/TENSORFOLD_PIN together.",
                    }
            elif expects_tf:
                return {
                    "id": "tensorfold_pin",
                    "status": "fail",
                    "message": "Superproject HEAD is missing gitlink commit entry for third_party/tensorfold.",
                    "fix": "Ensure third_party/tensorfold is committed as a gitlink matching third_party/TENSORFOLD_PIN.",
                }

    # 2. Verify checked-out submodule HEAD when third_party/tensorfold is its own git toplevel
    tf_dir = repo_root / "third_party" / "tensorfold"
    if tf_dir.is_dir():
        tf_real = tf_dir.resolve()
        tf_top_proc = run_fn(
            ["git", "-c", "safe.directory=*", "-C", str(tf_dir), "rev-parse", "--show-toplevel"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if tf_top_proc.returncode == 0 and tf_top_proc.stdout.strip():
            if Path(tf_top_proc.stdout.strip()).resolve() == tf_real:
                head_proc = run_fn(
                    ["git", "-c", "safe.directory=*", "-C", str(tf_dir), "rev-parse", "--verify", "HEAD"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if head_proc.returncode != 0 or not head_proc.stdout.strip():
                    return {
                        "id": "tensorfold_pin",
                        "status": "fail",
                        "message": "Failed to resolve third_party/tensorfold HEAD commit.",
                        "fix": f"Check out commit {pin_sha} in third_party/tensorfold.",
                    }
                tf_head = head_proc.stdout.strip()
                if tf_head != pin_sha:
                    return {
                        "id": "tensorfold_pin",
                        "status": "fail",
                        "message": f"third_party/tensorfold HEAD ({tf_head}) != third_party/TENSORFOLD_PIN ({pin_sha}).",
                        "fix": f"Check out commit {pin_sha} in third_party/tensorfold.",
                    }

    return {
        "id": "tensorfold_pin",
        "status": "pass",
        "message": f"TensorFold pin verified ({pin_sha[:12]}).",
    }


def compute_kernel_affected_scope(
    target_files: Sequence[Path],
    repo_root: Path,
    *,
    base_ref: str | None = "",
) -> dict[str, Any] | None:
    """Compute affected-benchmark scope; fails closed (propagates ValueError/RuntimeError) on invalid catalog/roles."""
    cat_path = repo_root / "models" / "catalog.json"
    if not cat_path.is_file():
        return None
    from tools.affected_benchmarks import compute_affected, load_catalog_data

    cat_data = load_catalog_data(catalog_path=cat_path, repo_root=repo_root)
    if not isinstance(cat_data.get("kernel_deps"), dict):
        return None
    rel_files = [_rel_display(p, repo_root) for p in target_files]
    return compute_affected(rel_files, repo_root=repo_root, catalog_data=cat_data, base_ref=str(base_ref or ""))


def _active_public_catalog_receipts(repo_root: Path) -> list[Path]:
    """Return measured receipt paths for active non-lab models in models/catalog.json."""
    cat_path = repo_root / "models" / "catalog.json"
    if not cat_path.is_file():
        return []
    try:
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rel_ver_s = str((cat.get("release") or {}).get("version") or "0.1.0").strip().lstrip("v")

    def _pver(v: str) -> tuple[int, ...]:
        parts = []
        for x in v.strip().lstrip("v").split("."):
            try:
                parts.append(int(x))
            except ValueError:
                parts.append(0)
        return tuple(parts)

    target_v = _pver(rel_ver_s)
    out: list[Path] = []
    seen: set[Path] = set()
    for m in cat.get("models") or []:
        if not isinstance(m, dict) or m.get("lab_only", False):
            continue
        m_rel = str(m.get("public_release", "0.1.0"))
        if _pver(m_rel) > target_v:
            continue
        for rrel in m.get("measured_receipts") or []:
            rp = (repo_root / str(rrel)).resolve()
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                out.append(rp)
    return out


def check_kernel_lane(
    target_files: Sequence[Path],
    receipt_files: Sequence[Path],
    repo_root: Path,
    *,
    require_real: bool = False,
    is_clean_full_scan: bool = False,
    allow_stale_receipts: bool = False,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Lane 3 verification: Lane 1 checks + kernel autotuning contract + 3-way `--bench-parity-cost` proof."""
    checks: list[dict[str, Any]] = [check_kernel_tuning_contract(repo_root)]
    if receipt_files:
        checks.extend(
            check_receipt_lane(receipt_files, repo_root, require_real=require_real, check_tiles=True, run_fn=run_fn)
        )

    # Locate candidate proof/receipt JSON files (exclude retired benchmarks/archive/)
    json_candidates: list[Path] = []
    seen: set[Path] = set()
    for p in [*receipt_files, *target_files]:
        if p.is_file() and p.suffix.lower() == ".json" and not _is_archived_benchmark(p):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                json_candidates.append(rp)
    if is_clean_full_scan and not receipt_files:
        for rp in _active_public_catalog_receipts(repo_root):
            if rp not in seen:
                seen.add(rp)
                json_candidates.append(rp)

    proof_results: list[dict[str, Any]] = []
    valid_proofs = 0
    for jp in json_candidates:
        obj, err = _load_json_safe(jp)
        if err or obj is None:
            continue
        # Only evaluate hybrid benchmark receipts or explicit parity-cost proof JSONs
        # (skip unrelated configs like catalog.json and standalone baselines without batch_points).
        schema_val = obj.get("schema")
        if schema_val == STANDALONE_BASELINE_SCHEMA and "batch_points" not in obj and "points" not in obj:
            continue
        is_receipt = schema_val == BENCHMARK_SCHEMA
        is_proof = (
            "batch_points" in obj
            or "points" in obj
            or isinstance((obj.get("metrics") or {}).get("roofline"), dict)
            or "parity" in obj
        )
        if not (is_receipt or is_proof):
            continue
        ok, errs, summary = validate_parity_cost_proof(obj)
        proof_results.append(
            {
                "file": _rel_display(jp, repo_root),
                "ok": ok,
                "errors": errs,
                "summary": summary,
            }
        )
        if ok:
            valid_proofs += 1

    env_waive = os.environ.get("HYBRIDAFD_ALLOW_STALE_RECEIPTS", "").strip().lower() in {"1", "true", "yes"}
    waived = bool(allow_stale_receipts or env_waive)

    if not proof_results:
        checks.append(
            {
                "id": "kernel_parity_cost_proof",
                "status": "warn" if waived else "fail",
                "message": (
                    "Kernel lane parity-cost proof deferred under HYBRIDAFD_ALLOW_STALE_RECEIPTS waiver."
                    if waived
                    else "Kernel lane requires a 3-way `--bench-parity-cost` proof (receipt or proof JSON) with CUDA-exact parity."
                ),
                "fix": "Attach a benchmark receipt with `metrics.roofline.empirical_floors.batch_points` and `metrics.parity.status == 'exact'`, or a `--bench-parity-cost` proof JSON.",
            }
        )
    elif any(not r["ok"] for r in proof_results) or valid_proofs == 0:
        bad = [r for r in proof_results if not r["ok"]]
        checks.append(
            {
                "id": "kernel_parity_cost_proof",
                "status": "fail",
                "message": f"3-way `--bench-parity-cost` CUDA-exact parity proof failed for {len(bad)} artifact(s).",
                "fix": "Include `t_mem_copy_us`, `t_relaxed_us`, `t_exact_us` and ensure CUDA-exact parity passes with no relaxed-math regression.",
                "details": {"artifacts": proof_results},
            }
        )
    else:
        checks.append(
            {
                "id": "kernel_parity_cost_proof",
                "status": "pass",
                "message": f"3-way `--bench-parity-cost` CUDA-exact parity proof verified ({valid_proofs} artifact(s)).",
                "details": {"artifacts": proof_results},
            }
        )
    return checks


def check_code_lane(
    target_files: Sequence[Path],
    repo_root: Path,
    *,
    skip_tests: bool = False,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Lane 4 verification: kernel autotuning contract + unit tests + publish_tiles check."""
    checks: list[dict[str, Any]] = [check_kernel_tuning_contract(repo_root)]

    if not skip_tests:
        test_dirs: list[str] = []
        if (repo_root / "cli").is_dir() and list((repo_root / "cli").glob("test_*.py")):
            test_dirs.append("cli")
        if (repo_root / "dashboard").is_dir() and list((repo_root / "dashboard").glob("test_*.py")):
            test_dirs.append("dashboard")
        # Include top-level tests/ if present and self-contained (e.g. HybridAFD repo)
        if (repo_root / "tests").is_dir() and list((repo_root / "tests").glob("test_*.py")) and not (repo_root / "evidence").is_dir():
            test_dirs.append("tests")

        if not test_dirs:
            checks.append(
                {
                    "id": "unit_tests",
                    "status": "skipped",
                    "message": "No unit test directories discovered.",
                }
            )
        else:
            failures: list[dict[str, Any]] = []
            ran: list[str] = []
            for td in test_dirs:
                proc = run_fn(
                    [sys.executable, "-m", "unittest", "discover", "-s", td, "-p", "test_*.py"],
                    cwd=str(repo_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                ran.append(td)
                if proc.returncode != 0:
                    failures.append(
                        {"dir": td, "exit_code": proc.returncode, "output": (proc.stdout + "\n" + proc.stderr).strip()[-2000:]}
                    )
            checks.append(
                {
                    "id": "unit_tests",
                    "status": "fail" if failures else "pass",
                    "message": (
                        f"Unit tests failed in {', '.join(f['dir'] for f in failures)}."
                        if failures
                        else f"Unit tests passed ({', '.join(ran)})."
                    ),
                    "fix": "Run `python3 -m unittest discover -s <dir> -p 'test_*.py' -v` to debug." if failures else "",
                    "details": {"dirs": ran, "failures": failures},
                }
            )

    docs_or_dash_touched = any(
        _rel_display(p, repo_root) in ("README.md", "models/catalog.json")
        or _rel_display(p, repo_root).startswith(("dashboard/", "docs/", "benchmarks/receipts/"))
        for p in target_files
    )
    if docs_or_dash_touched:
        checks.append(check_publish_tiles(repo_root, run_fn=run_fn))

    return checks


def check_naming_and_jargon_hygiene(repo_root: Path) -> dict[str, Any]:
    """Enforce architectural code naming (no sequential _v2.._v9 suffixes) and public terminology hygiene."""
    violations: list[str] = []
    seq_ver_rx = re.compile(r"_v[2-9][a-z]?(?![A-Za-z0-9])")

    # 1. Code filenames in exported source trees (excluding receipts, cards, and lab-only bench script)
    code_dirs = ("cli", "cuda", "metal", "proto", "slicer", "tools", "scripts", "dashboard", "coordinators")
    code_exts = {".py", ".zig", ".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".mm", ".m", ".metal", ".js", ".sh"}
    for dname in code_dirs:
        dpath = repo_root / dname
        if not dpath.is_dir():
            continue
        for p in sorted(dpath.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in code_exts:
                continue
            rel = p.relative_to(repo_root).as_posix()
            if "/__pycache__/" in f"/{rel}":
                continue
            if seq_ver_rx.search(p.stem):
                violations.append(f"{rel}: code filename uses sequential version suffix")

    # 2. Public-facing exported docs, UI, and templates must not carry internal 'Gate 5' or 'HybridAFD Studio' jargon
    jargon_rx = re.compile(r"\bGate\s+5\b|\bGATE\s+5\b|\bHybridAFD\s+Studio\b|\bStudio\s+Showcase\b|\bStudio\s+Benchmark\b")
    public_targets: list[Path] = []
    for rel in (
        "README.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "docs/VERSIONING.md",
        "docs/BENCHMARKS.md",
        "docs/DASHBOARD.md",
        "docs/ARCHITECTURE.md",
        "docs/HARDWARE_AND_NETWORKING.md",
        "docs/models/deepseek-v41-flash.md",
        "dashboard/card_svg.py",
        ".github/PULL_REQUEST_TEMPLATE.md",
    ):
        fp = repo_root / rel
        if fp.is_file():
            public_targets.append(fp)
    for drel in ("dashboard/ui", ".github/ISSUE_TEMPLATE"):
        dp = repo_root / drel
        if dp.is_dir():
            for fp in sorted(dp.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in {".md", ".yml", ".yaml", ".js", ".html", ".css"}:
                    public_targets.append(fp)

    for fp in sorted(set(public_targets)):
        rel = fp.relative_to(repo_root).as_posix()
        try:
            txt = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lno, line in enumerate(txt.splitlines(), 1):
            if ALLOW_MARKER in line:
                continue
            m = jargon_rx.search(line)
            if m:
                violations.append(f"{rel}:{lno}: public surface contains internal jargon {m.group(0)!r}")

    if violations:
        return {
            "id": "naming_and_jargon_hygiene",
            "status": "fail",
            "message": f"Naming/jargon hygiene failed ({len(violations)} violation(s)).",
            "fix": "Use architectural code names (no _v2.._v9 suffixes) and public 'Roofline'/'Dashboard' terminology.",
            "details": {"violations": violations[:40]},
        }
    return {
        "id": "naming_and_jargon_hygiene",
        "status": "pass",
        "message": "Exported code filenames and public docs/UI passed naming & jargon hygiene.",
    }


def check_release_version_consistency(repo_root: Path) -> dict[str, Any]:
    """Verify VERSION, build.zig.zon, metal/common/version.zig, pyproject.toml, cli/__init__.py, models/catalog.json, CHANGELOG.md, and native binaries agree on release version."""
    found: dict[str, str | None] = {}

    ver_file = repo_root / "VERSION"
    if ver_file.is_file():
        v_txt = ver_file.read_text(encoding="utf-8").strip()
        found["VERSION"] = v_txt if re.fullmatch(r"\d+\.\d+\.\d+", v_txt) else None

    bzz_file = repo_root / "build.zig.zon"
    if bzz_file.is_file():
        m = re.search(r'\.version\s*=\s*"([^"]+)"', bzz_file.read_text(encoding="utf-8"))
        found["build.zig.zon"] = m.group(1).strip() if m else None

    vz_file = repo_root / "metal" / "common" / "version.zig"
    if vz_file.is_file():
        m = re.search(r'pub const VERSION:\s*\[\]const u8\s*=\s*"([^"]+)"', vz_file.read_text(encoding="utf-8"))
        found["metal/common/version.zig"] = m.group(1).strip() if m else None

    pyproj = repo_root / "pyproject.toml"
    if pyproj.is_file():
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj.read_text(encoding="utf-8"), re.MULTILINE)
        found["pyproject.toml"] = m.group(1).strip() if m else None
    else:
        found["pyproject.toml"] = None

    cli_init = repo_root / "cli" / "__init__.py"
    if cli_init.is_file():
        m = re.search(r'^__version__\s*=\s*"([^"]+)"', cli_init.read_text(encoding="utf-8"), re.MULTILINE)
        found["cli/__init__.py"] = m.group(1).strip() if m else None
    else:
        found["cli/__init__.py"] = None

    cat_path = repo_root / "models" / "catalog.json"
    if cat_path.is_file():
        cat_obj, err = _load_json_safe(cat_path)
        found["models/catalog.json"] = (
            str((cat_obj.get("release") or {}).get("version") or "").strip() or None
            if err is None and isinstance(cat_obj, dict)
            else None
        )
    else:
        found["models/catalog.json"] = None

    changelog = repo_root / "CHANGELOG.md"
    if changelog.is_file():
        m = re.search(r"^##\s+\[(\d+\.\d+\.\d+)\]", changelog.read_text(encoding="utf-8"), re.MULTILINE)
        found["CHANGELOG.md"] = m.group(1).strip() if m else None
    else:
        found["CHANGELOG.md"] = None

    for nrel, bin_name, decoupled_sym in (
        ("metal/afd_moe_worker.zig", "hybridafd-mac-worker", "common_version.VERSION"),
        ("metal/tune_metal.mm", "hybridafd-tune-metal", "HYBRIDAFD_VERSION"),
        ("cuda/tp_rank1_main.cpp", "hybridafd-dsv41-rank1", "HYBRIDAFD_VERSION"),
        ("metal/affine_moe_worker.zig", "hybridafd-metal-affine", "common_version.VERSION"),
    ):
        npath = repo_root / nrel
        if npath.is_file():
            ntxt = npath.read_text(encoding="utf-8")
            if decoupled_sym in ntxt:
                found[nrel] = found.get("VERSION") or found.get("metal/common/version.zig")
            else:
                m = re.search(rf"{re.escape(bin_name)}\s+(\d+\.\d+\.\d+)\s+\(proto=v", ntxt)
                found[nrel] = m.group(1).strip() if m else None

    missing = [k for k, v in found.items() if not v]
    distinct = sorted({v for v in found.values() if v})
    if missing or len(distinct) != 1:
        return {
            "id": "release_version_consistency",
            "status": "fail",
            "message": f"Release version mismatch across manifests/binaries: {found}",
            "fix": "Ensure VERSION, build.zig.zon, metal/common/version.zig, pyproject.toml, cli/__init__.py, models/catalog.json, CHANGELOG.md, and native --version banners declare the exact same SemVer.",
            "details": {"versions": found},
        }
    return {
        "id": "release_version_consistency",
        "status": "pass",
        "message": f"Release version consistent across manifests and native --version banners ({distinct[0]}).",
        "details": {"version": distinct[0]},
    }


MAX_PUBLIC_ANCHORS_PER_MODEL = 4
MAX_PUBLIC_ANCHORS_TOTAL = 16


def _parse_semver_tuple(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for seg in str(ver or "0.1.0").strip().lstrip("v").split("."):
        try:
            parts.append(int(seg))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _anchor_model_family_key(model: dict[str, Any]) -> str:
    """Group sibling quants (e.g. Qwen4 FP8/BF16) under one canonical model-family key."""
    raw = str(model.get("upstream_repo") or model.get("slug") or "").strip()
    for suf in ("-FP8", "-BF16", "-FP16", "-MXFP4", "-NVFP4", "-fp8", "-bf16", "-mxfp4", "-nvfp4"):
        if raw.endswith(suf):
            return raw[: -len(suf)].lower()
    return raw.lower()


def check_public_anchor_cap(
    repo_root: Path,
    *,
    max_per_model: int = MAX_PUBLIC_ANCHORS_PER_MODEL,
    max_total: int = MAX_PUBLIC_ANCHORS_TOTAL,
    enforce_cap: bool | None = None,
) -> dict[str, Any]:
    """Enforce public anchor portfolio caps (<= 4 public anchors/model family, <= 16 total).

    - Receipts explicitly marked `"anchor": false` are validated as certified calibration/archive
      receipts and excluded from the public anchor counts.
    - Models marked `"lab_only": true` are excluded from public anchor counts.
    - Optional catalog-level `anchor_receipts` lists override the default `measured_receipts`
      anchor set (still honoring receipt-level `"anchor": false`).
    - Full portfolio enforcement (`<= 4/model`, `<= 16 total`) activates automatically when
      `catalog.release.version >= 0.3.0` (or `enforce_cap=True`). For earlier releases (< 0.3.0),
      `"anchor"` boolean types are validated everywhere and `<= 4/model` is enforced on models
      declaring `public_release >= 0.3.0` without breaking historical v0.1.0/v0.2.0 catalogs.
    """
    cat_path = repo_root / "models" / "catalog.json"
    if not cat_path.is_file():
        return {
            "id": "public_anchor_cap",
            "status": "skipped",
            "message": "Public anchor cap check skipped (models/catalog.json absent).",
        }

    cat_doc, err = _load_json_safe(cat_path)
    if err is not None or cat_doc is None:
        return {
            "id": "public_anchor_cap",
            "status": "fail",
            "message": f"Cannot evaluate public anchor cap: invalid models/catalog.json ({err}).",
            "fix": "Fix JSON syntax in models/catalog.json.",
        }

    rel_str = str((cat_doc.get("release") or {}).get("version") or "0.1.0").strip().lstrip("v")
    rel_ver = _parse_semver_tuple(rel_str)
    strict_cap = (rel_ver >= (0, 3, 0)) if enforce_cap is None else bool(enforce_cap)

    violations: list[str] = []
    anchors_by_family: dict[str, list[str]] = {}
    non_anchors_by_family: dict[str, list[str]] = {}
    enforced_families: set[str] = set()
    all_enforced_anchors: set[str] = set()
    standalone_anchors: list[str] = []
    slug_to_scope: dict[str, tuple[str, bool, bool]] = {}  # slug -> (fam, in_cap_scope, excluded_lab_or_future)

    # When top-level authoritative `anchor_receipts` registry is present in models/catalog.json (D7),
    # it is 100% authoritative for portfolio anchor counting and overrides receipt-level `anchor` flags.
    top_anchor_registry = cat_doc.get("anchor_receipts")
    if isinstance(top_anchor_registry, dict) and top_anchor_registry:
        seen_top: set[str] = set()
        for fam_key, raw_paths in top_anchor_registry.items():
            fam = str(fam_key).strip()
            if not fam:
                violations.append("models/catalog.json: anchor_receipts contains empty family key.")
                continue
            if not isinstance(raw_paths, list) or not raw_paths or not all(isinstance(p, str) and p.strip() for p in raw_paths):
                violations.append(f"models/catalog.json: anchor_receipts.{fam} must be a non-empty list of paths.")
                continue
            enforced_families.add(fam)
            for raw_p in raw_paths:
                rrel = raw_p.strip().replace("\\", "/").lstrip("./")
                if rrel in seen_top:
                    violations.append(f"models/catalog.json: duplicate anchor_receipts entry {rrel!r}.")
                    continue
                seen_top.add(rrel)
                anchors_by_family.setdefault(fam, []).append(rrel)
                all_enforced_anchors.add(rrel)
                if rrel.startswith("benchmarks/baselines/"):
                    standalone_anchors.append(rrel)
                rp = repo_root / rrel
                if rp.is_file():
                    robj, rerr = _load_json_safe(rp)
                    if rerr is None and isinstance(robj, dict) and "anchor" in robj and not isinstance(robj["anchor"], bool):
                        violations.append(
                            f"{rrel}: optional field 'anchor' must be a boolean (got {type(robj['anchor']).__name__})."
                        )
    else:
        for m in cat_doc.get("models") or []:
            if not isinstance(m, dict):
                continue
            slug = str(m.get("slug") or "<unknown>")
            fam = _anchor_model_family_key(m)
            if bool(m.get("lab_only", False)):
                slug_to_scope[slug] = (fam, False, True)
                continue
            m_rel = _parse_semver_tuple(str(m.get("public_release", "0.1.0")))
            if strict_cap and m_rel > rel_ver:
                slug_to_scope[slug] = (fam, False, True)
                continue
            in_cap_scope = strict_cap or (m_rel >= (0, 3, 0))
            slug_to_scope[slug] = (fam, in_cap_scope, False)
            if in_cap_scope:
                enforced_families.add(fam)

            raw_anchor_list = m.get("anchor_receipts")
            catalog_anchor_set: set[str] | None = None
            if raw_anchor_list is not None:
                if not isinstance(raw_anchor_list, list) or not all(isinstance(x, str) and x.strip() for x in raw_anchor_list):
                    violations.append(f"models/catalog.json ({slug}): anchor_receipts must be a list of non-empty strings.")
                    continue
                catalog_anchor_set = {str(x).strip().lstrip("./") for x in raw_anchor_list}

            receipt_rels: list[str] = []
            seen_m: set[str] = set()
            for raw_r in list(m.get("measured_receipts") or []) + (list(raw_anchor_list) if isinstance(raw_anchor_list, list) else []):
                norm_r = str(raw_r).strip().lstrip("./")
                if norm_r and norm_r not in seen_m:
                    seen_m.add(norm_r)
                    receipt_rels.append(norm_r)

            for rrel in receipt_rels:
                rp = repo_root / rrel
                rec_anchor: Any = None
                if rp.is_file():
                    robj, rerr = _load_json_safe(rp)
                    if rerr is None and isinstance(robj, dict) and "anchor" in robj:
                        rec_anchor = robj["anchor"]
                        if not isinstance(rec_anchor, bool):
                            violations.append(
                                f"{rrel}: optional field 'anchor' must be a boolean (got {type(rec_anchor).__name__})."
                            )
                            continue

                if rec_anchor is False:
                    is_anchor = False
                elif catalog_anchor_set is not None:
                    is_anchor = rrel in catalog_anchor_set
                else:
                    is_anchor = True

                if is_anchor:
                    if rrel not in anchors_by_family.setdefault(fam, []):
                        anchors_by_family[fam].append(rrel)
                    if in_cap_scope:
                        all_enforced_anchors.add(rrel)
                else:
                    if rrel not in non_anchors_by_family.setdefault(fam, []):
                        non_anchors_by_family[fam].append(rrel)

        # Also count active public standalone baselines under benchmarks/baselines/*.json
        bl_dir = repo_root / "benchmarks" / "baselines"
        if bl_dir.is_dir():
            for bp in sorted(bl_dir.glob("*.json")):
                brel = _rel_display(bp, repo_root)
                bobj, berr = _load_json_safe(bp)
                if berr is not None or not isinstance(bobj, dict):
                    continue
                if bobj.get("schema") != STANDALONE_BASELINE_SCHEMA:
                    violations.append(
                        f"{brel}: file under benchmarks/baselines/ must declare schema={STANDALONE_BASELINE_SCHEMA!r} (got {bobj.get('schema')!r})."
                    )
                    continue
                rec_anchor = None
                if "anchor" in bobj:
                    rec_anchor = bobj["anchor"]
                    if not isinstance(rec_anchor, bool):
                        violations.append(
                            f"{brel}: optional field 'anchor' must be a boolean (got {type(rec_anchor).__name__})."
                        )
                        continue
                bmodel = bobj.get("model") if isinstance(bobj.get("model"), dict) else {}
                bslug = str(bmodel.get("slug") or bobj.get("model_slug") or "").strip()
                if bslug in slug_to_scope:
                    bfam, b_in_scope, b_excluded = slug_to_scope[bslug]
                    if b_excluded:
                        continue
                else:
                    bfam = _anchor_model_family_key({"slug": bslug or bp.stem, "upstream_repo": bmodel.get("hf_repo") or ""})
                    b_in_scope = strict_cap
                    if b_in_scope:
                        enforced_families.add(bfam)

                if rec_anchor is False:
                    if brel not in non_anchors_by_family.setdefault(bfam, []):
                        non_anchors_by_family[bfam].append(brel)
                else:
                    if brel not in anchors_by_family.setdefault(bfam, []):
                        anchors_by_family[bfam].append(brel)
                    if b_in_scope:
                        all_enforced_anchors.add(brel)
                        standalone_anchors.append(brel)

    for fam in sorted(enforced_families):
        fam_anchors = anchors_by_family.get(fam, [])
        if len(fam_anchors) > max_per_model:
            violations.append(
                f"Model family '{fam}' has {len(fam_anchors)} public anchor(s), exceeding cap <= {max_per_model} "
                f"(mark extra calibration/archive receipts with '\"anchor\": false')."
            )

    if strict_cap and len(all_enforced_anchors) > max_total:
        violations.append(
            f"Total active public anchors ({len(all_enforced_anchors)}) exceeds cap <= {max_total} "
            f"across {len(enforced_families)} model family(ies)."
        )

    lab_anchors_by_family: dict[str, list[str]] = {}
    raw_lab_anchors = cat_doc.get("lab_anchor_receipts")
    if isinstance(raw_lab_anchors, dict):
        for fam_key, raw_paths in raw_lab_anchors.items():
            fam = str(fam_key).strip()
            if not fam or not isinstance(raw_paths, list):
                continue
            lab_anchors_by_family[fam] = [
                str(p).strip().replace("\\", "/").lstrip("./")
                for p in raw_paths
                if isinstance(p, str) and p.strip()
            ]

    details = {
        "release_version": rel_str,
        "strict_portfolio_cap": strict_cap,
        "max_per_model": max_per_model,
        "max_total": max_total,
        "enforced_anchor_total": len(all_enforced_anchors),
        "standalone_anchor_count": len(standalone_anchors),
        "anchors_by_family": {k: len(v) for k, v in sorted(anchors_by_family.items()) if k in enforced_families},
        "lab_anchors_by_family": {k: len(v) for k, v in sorted(lab_anchors_by_family.items()) if v},
        "lab_anchor_total": sum(len(v) for v in lab_anchors_by_family.values()),
        "non_anchors_by_family": {k: len(v) for k, v in sorted(non_anchors_by_family.items()) if v},
    }
    if violations:
        return {
            "id": "public_anchor_cap",
            "status": "fail",
            "message": f"Public anchor cap violated ({len(violations)} violation(s)).",
            "fix": f"Keep <= {max_per_model} public anchors per model family and <= {max_total} total public anchors (mark calibration/archive receipts with '\"anchor\": false').",
            "details": {**details, "violations": violations},
        }
    return {
        "id": "public_anchor_cap",
        "status": "pass",
        "message": (
            f"Public anchor cap passed ({len(all_enforced_anchors)}/{max_total} total across "
            f"{len(enforced_families)} family(ies), all <= {max_per_model}/model)."
            if strict_cap
            else f"Public anchor cap passed for v0.3.0+ models ({len(all_enforced_anchors)} anchors across "
            f"{len(enforced_families)} v0.3.0+ family(ies), all <= {max_per_model}/model; full <= {max_total} cap activates at release 0.3.0)."
        ),
        "details": details,
    }


def _published_clock_warnings(root, response, names):
    """Keep the validator warnings intact and report an independently reviewed finding."""
    if not (root / "bench/clock_review.py").is_file():
        return []
    from bench.clock_review import published
    try:
        return published(root, json.loads(response), names)
    except (TypeError, ValueError):
        return []


def check_anchor_receipts_tier0(
    repo_root: Path,
    *,
    allow_stale_receipts: bool = False,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Run Tier 0 fail-closed validator across all authoritative D7 anchor receipts & baselines.

    Strictly fail-closed:
      - Reads the operator-owned `models/catalog.json["anchor_receipts"]` registry.
      - NEVER returns `"skipped"` if `anchor_receipts` is missing/empty, zero anchors resolve,
        `bench/validate_receipts.py` is absent, or any registered anchor file is missing on disk.
      - Passes `--check-fingerprints` whenever `not allow_stale_receipts` and `models/catalog.json`
        declares `kernel_deps` + `kernel_dep_roles`, so un-reverified anchor `performance_only_drift`
        (exit 2) or `numerics_drift` (exit 1) directly blocks Tier 0.
      - Hard failures and unresolved anchor warnings block preflight. Reviewed clock findings remain visible.
    """
    env_waive = os.environ.get("HYBRIDAFD_ALLOW_STALE_RECEIPTS", "").strip().lower() in {"1", "true", "yes"}
    waived_stale = bool(allow_stale_receipts or env_waive)

    vr_script = repo_root / "bench" / "validate_receipts.py"
    if not vr_script.is_file():
        return {
            "id": "anchor_receipts_tier0",
            "status": "fail",
            "message": "Tier 0 anchor receipt check failed closed (bench/validate_receipts.py missing).",
            "fix": "Ensure bench/validate_receipts.py is present in the repository.",
        }

    from bench.validate_receipts import load_authoritative_anchor_registry

    registry, reg_err = load_authoritative_anchor_registry(repo_root)
    if reg_err is not None:
        return {
            "id": "anchor_receipts_tier0",
            "status": "fail",
            "message": f"Tier 0 anchor receipt check failed closed: {reg_err}.",
            "fix": "Fix the authoritative top-level anchor_receipts registry in models/catalog.json.",
            "details": {"error": reg_err},
        }
    if not registry:
        return {
            "id": "anchor_receipts_tier0",
            "status": "fail",
            "message": "Tier 0 anchor receipt check failed closed (models/catalog.json missing non-empty top-level anchor_receipts registry).",
            "fix": "Populate the authoritative top-level anchor_receipts registry in models/catalog.json.",
            "details": {"checked": 0, "registered": 0},
        }

    # Enable --check-fingerprints whenever not waived and catalog declares kernel_deps + kernel_dep_roles
    cat_obj, _ = _load_json_safe(repo_root / "models" / "catalog.json")
    check_fp = (
        not waived_stale
        and isinstance(cat_obj, dict)
        and isinstance(cat_obj.get("kernel_deps"), dict)
        and isinstance(cat_obj.get("kernel_dep_roles"), dict)
    )

    existing_anchor_files: list[Path] = []
    missing_anchor_paths: list[str] = []
    for rel in sorted(registry):
        fp = repo_root / rel
        if fp.is_file():
            existing_anchor_files.append(fp)
        else:
            missing_anchor_paths.append(rel)

    parsed: dict[str, Any] | None = None
    proc_rc = 0
    if existing_anchor_files:
        cmd = [sys.executable, str(vr_script), "--json"]
        if check_fp:
            cmd.append("--check-fingerprints")
        cmd.extend(str(p) for p in existing_anchor_files)
        proc = run_fn(
            cmd,
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        proc_rc = proc.returncode
        try:
            raw = json.loads(proc.stdout)
            if isinstance(raw, dict):
                parsed = raw
        except Exception:
            parsed = None

    if proc_rc == 2 and not missing_anchor_paths and existing_anchor_files:
        reviewed = _published_clock_warnings(repo_root, proc.stdout, registry)
        if reviewed:
            return {
                "id": "anchor_receipts_tier0", "status": "pass",
                "message": f"Checked {len(registry)} anchors with {len(reviewed)} reviewed timing findings in docs/BENCHMARK_FINDINGS.md.",
                "details": {"registered": len(registry), "checked": len(existing_anchor_files),
                            "exit_code": 2, "reviewed_timing_warnings": reviewed, "missing_anchors": []},
            }
    if (
        not missing_anchor_paths
        and existing_anchor_files
        and proc_rc == 0
        and parsed is not None
        and parsed.get("ok") is True
        and int(parsed.get("warned") or 0) == 0
    ):
        return {
            "id": "anchor_receipts_tier0",
            "status": "pass",
            "message": f"Tier 0 fail-closed validator passed on all {len(existing_anchor_files)} authoritative anchor receipt(s)/baseline(s).",
            "details": {
                "registered": len(registry),
                "checked": len(existing_anchor_files),
                "missing_anchors": [],
                "exit_code": 0,
            },
        }

    # §6.3 alignment with check_kernel_receipt_staleness(): if an anchor's ONLY Tier 0 issue is
    # `kernel_fingerprint_perf_drift` (exit 2, zero other warnings/failures) AND >= 1 authoritative
    # anchor in the same (quant_family, host_class) has fresh split numerics + performance fingerprints
    # and clean Tier 0 pass, downgrade sibling perf-drift anchors to non-blocking `warn`.
    if (
        check_fp
        and not missing_anchor_paths
        and existing_anchor_files
        and proc_rc == 2
        and parsed is not None
        and parsed.get("ok") is True
        and int(parsed.get("failed") or 0) == 0
        and isinstance(parsed.get("results"), list)
        and len(parsed["results"]) == len(existing_anchor_files)
    ):
        from tools.affected_benchmarks import verify_receipt_collection

        results_by_name: dict[str, dict[str, Any]] = {}
        results_aligned = True
        for res_item in parsed["results"]:
            if not isinstance(res_item, dict):
                results_aligned = False
                break
            r_name = res_item.get("name")
            if not isinstance(r_name, str) or not r_name.strip():
                results_aligned = False
                break
            norm_name = r_name.strip().replace("\\", "/")
            if norm_name in results_by_name:
                results_aligned = False
                break
            results_by_name[norm_name] = res_item

        anchor_by_rel: dict[str, Path] = {
            _rel_display(fp, repo_root).replace("\\", "/"): fp for fp in existing_anchor_files
        }
        if results_aligned and set(results_by_name.keys()) == set(anchor_by_rel.keys()):
            # Only anchors with clean Tier 0 pass (0 hard_fails, 0 soft_warns) qualify as fresh clearing anchors.
            anchor_records: list[tuple[str, dict[str, Any]]] = []
            clean_tier0_rels: set[str] = set()
            for rel_a, fp in sorted(anchor_by_rel.items()):
                res_item = results_by_name[rel_a]
                a_obj, a_err = _load_json_safe(fp)
                if a_err or a_obj is None:
                    continue
                anchor_records.append((rel_a, a_obj))
                if res_item.get("ok") is True and not res_item.get("hard_fails") and not res_item.get("soft_warns"):
                    clean_tier0_rels.add(rel_a)

            col = verify_receipt_collection(
                anchor_records,
                repo_root=repo_root,
                catalog_data=cat_obj,
                anchor_paths=set(anchor_by_rel.keys()),
            )
            cleared_by_rel = {
                c["path"]: c for c in (col.get("cleared_perf_drift") or [])
                if c.get("cleared_by") in clean_tier0_rels
            }

            cleared_siblings: list[dict[str, Any]] = []
            blocking_warns: list[str] = []
            for rel_a in sorted(anchor_by_rel.keys()):
                res_item = results_by_name[rel_a]
                if res_item.get("ok") is not True or res_item.get("hard_fails"):
                    blocking_warns.append(rel_a)
                    continue
                soft_warns = res_item.get("soft_warns") or []
                if not soft_warns:
                    continue
                warn_gates = sorted({str(g) for g in (res_item.get("warning_gates") or []) if str(g).strip()})
                citem = cleared_by_rel.get(rel_a)
                if warn_gates == ["kernel_fingerprint_perf_drift"] and citem is not None:
                    a_chips = sorted(str(c) for c in (citem.get("chips") or []) if str(c).strip())
                    cleared_siblings.append(
                        {
                            "path": rel_a,
                            "quant": str(citem.get("quant") or ""),
                            "chips": a_chips,
                            "host_class": ",".join(a_chips) or "unknown",
                            "cleared_by": citem.get("cleared_by"),
                            "host_class_anchor_verified": True,
                        }
                    )
                else:
                    blocking_warns.append(rel_a)

            if cleared_siblings and not blocking_warns:
                return {
                    "id": "anchor_receipts_tier0",
                    "status": "warn",
                    "message": (
                        f"Tier 0 anchor receipt check cleared {len(cleared_siblings)} sibling Class E "
                        f"performance_only_drift anchor(s) via fresh split-fingerprinted anchor in the same "
                        f"(quant_family, host_class)."
                    ),
                    "fix": (
                        "Optional: refresh sibling anchor receipt(s) on next sweep "
                        "(§6.3 requires >= 1 fresh anchor per host class for Class E performance drift)."
                    ),
                    "details": {
                        "registered": len(registry),
                        "checked": len(existing_anchor_files),
                        "missing_anchors": [],
                        "failed": 0,
                        "warned": len(cleared_siblings),
                        "exit_code": 2,
                        "cleared_sibling_perf_drift_anchors": cleared_siblings,
                        "warnings_by_gate": (parsed or {}).get("warnings_by_gate") or {},
                    },
                }

    failures_by_gate = dict((parsed or {}).get("failures_by_gate") or {})
    if missing_anchor_paths:
        failures_by_gate["missing_anchor_receipt"] = list(missing_anchor_paths)
    warnings_by_gate = (parsed or {}).get("warnings_by_gate") or {}
    failed_cnt = int((parsed or {}).get("failed") or 0) + len(missing_anchor_paths)
    warned_cnt = int((parsed or {}).get("warned") or 0)
    if not missing_anchor_paths and proc_rc == 2:
        msg = (
            f"Tier 0 anchor receipt check blocked by soft warning (exit 2) on "
            f"{warned_cnt or len(existing_anchor_files)} anchor receipt(s)."
        )
    else:
        miss_suffix = f" ({len(missing_anchor_paths)} missing on disk)" if missing_anchor_paths else ""
        msg = (
            f"Tier 0 fail-closed validator failed on {failed_cnt or len(registry)}/{len(registry)} "
            f"authoritative anchor receipt(s)/baseline(s){miss_suffix} (exit {proc_rc or 1})."
        )
    return {
        "id": "anchor_receipts_tier0",
        "status": "fail",
        "message": msg,
        "fix": "Run `python3 bench/validate_receipts.py benchmarks/receipts --include-baselines --summary-by-gate` to inspect failing gates.",
        "details": {
            "registered": len(registry),
            "checked": len(existing_anchor_files),
            "missing_anchors": missing_anchor_paths,
            "failed": failed_cnt,
            "warned": warned_cnt,
            "exit_code": proc_rc if proc_rc != 0 else 1,
            "failures_by_gate": failures_by_gate,
            "warnings_by_gate": warnings_by_gate,
        },
    }


def _run_optional_preflight_ext(repo_root: Path, base_ref: str | None) -> list[dict[str, Any]]:
    """Invoke optional local extension checks when `tools/preflight_ext.py` exists on disk."""
    repo_ext = repo_root / "tools" / "preflight_ext.py"
    if not repo_ext.is_file():
        return []
    import importlib.util

    ext_rel = _rel_display(repo_ext, repo_root)
    try:
        spec = importlib.util.spec_from_file_location("_preflight_ext", repo_ext)
        if spec is None or spec.loader is None:
            return [
                {
                    "id": "preflight_ext",
                    "status": "fail",
                    "message": f"Optional extension {ext_rel} exists on disk but failed to create an import spec.",
                    "fix": "Inspect the local preflight extension module for import/loader errors.",
                }
            ]
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:
        return [
            {
                "id": "preflight_ext",
                "status": "fail",
                "message": f"Optional extension {ext_rel} failed to import: {type(exc).__name__}: {exc}",
                "fix": "Fix syntax or import errors in the local preflight extension module.",
            }
        ]
    runner = getattr(mod, "run_lab_checks", None)
    if not callable(runner):
        return [
            {
                "id": "preflight_ext",
                "status": "fail",
                "message": f"Optional extension {ext_rel} lacks callable `run_lab_checks(repo_root, base_ref)`.",
                "fix": "Export callable `run_lab_checks(repo_root, base_ref)` from the local preflight extension module.",
            }
        ]
    try:
        return list(runner(repo_root, base_ref))
    except Exception as exc:
        return [
            {
                "id": "preflight_ext",
                "status": "fail",
                "message": f"Optional extension {ext_rel} raised during execution: {type(exc).__name__}: {exc}",
                "fix": "Inspect and fix the exception raised by the local preflight extension module.",
            }
        ]


def run_preflight(
    *,
    lane: str = "auto",
    files: Sequence[str] | None = None,
    base_ref: str | None = None,
    strict_tools: bool = False,
    require_real: bool = False,
    skip_tests: bool = False,
    allow_stale_receipts: bool = False,
    model_slugs: Sequence[str] | None = None,
    repo_root: Path | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Execute the complete pre-flight suite and return a structured result payload."""
    if lane not in LANES:
        raise ValueError(f"Unsupported lane {lane!r}; expected one of {LANES}")

    root = (repo_root or REPO_ROOT).resolve()
    target_files = discover_target_files(root, explicit_files=files, base_ref=base_ref)
    is_clean_full_scan = False
    if not files and not base_ref:
        st_proc = run_fn(
            ["git", "-c", "core.quotepath=off", "-C", str(root), "status", "--porcelain", "-z"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if st_proc.returncode != 0 or not st_proc.stdout:
            is_clean_full_scan = True
    resolved_lane = detect_lane(target_files, root) if lane == "auto" else lane

    checks: list[dict[str, Any]] = []
    # 1. Privacy, repo-size & docs link/terminology hygiene (blocking everywhere)
    checks.extend(check_privacy_and_size(target_files, root))
    checks.extend(check_docs_integrity_and_terminology(target_files, root))

    # 2. Fast, low-noise linting
    checks.extend(
        check_linters(
            target_files,
            root,
            strict_tools=strict_tools,
            which_fn=which_fn,
            run_fn=run_fn,
        )
    )

    # 2b. Cross-repo anti-drift contracts (CLI <-> docs, catalog <-> kernel/tuning/planner)
    cli_docs_chk = check_cli_docs_contract(root)
    if cli_docs_chk["status"] != "skipped":
        checks.append(cli_docs_chk)
    cat_kernel_chk = check_catalog_kernel_consistency(root)
    if cat_kernel_chk["status"] != "skipped":
        checks.append(cat_kernel_chk)
    anti_hardcode_chk = check_no_hardcoded_model_dims(root)
    if anti_hardcode_chk["status"] != "skipped":
        checks.append(anti_hardcode_chk)
    pkg_iso_chk = check_package_isolation(root)
    if pkg_iso_chk["status"] != "skipped":
        checks.append(pkg_iso_chk)
    tf_pin_chk = check_tensorfold_pin(root, run_fn=run_fn)
    if tf_pin_chk["status"] != "skipped":
        checks.append(tf_pin_chk)
    checks.append(check_naming_and_jargon_hygiene(root))
    checks.append(check_release_version_consistency(root))
    anchor_cap_chk = check_public_anchor_cap(root)
    if anchor_cap_chk["status"] != "skipped":
        checks.append(anchor_cap_chk)
    checks.extend(_run_optional_preflight_ext(root, base_ref))

    # 3. Lane-specific performance, catalog, parity & anti-tamper gates
    receipt_files = [p for p in target_files if _is_receipt_json(p)]
    if resolved_lane in ("kernel", "receipt") or (resolved_lane == "profile" and not files) or receipt_files:
        checks.append(
            check_anchor_receipts_tier0(
                root,
                allow_stale_receipts=allow_stale_receipts,
                run_fn=run_fn,
            )
        )
    if receipt_files:
        checks.append(check_receipt_fingerprint_integrity(receipt_files, root, base_ref=base_ref))
    affected_benchmarks: dict[str, Any] | None = None
    if resolved_lane == "receipt":
        checks.extend(
            check_receipt_lane(
                receipt_files,
                root,
                require_real=require_real,
                check_tiles=True,
                run_fn=run_fn,
            )
        )
    elif resolved_lane == "profile":
        checks.extend(
            check_profile_lane(
                root,
                receipt_files,
                model_slugs=model_slugs,
                require_real=require_real,
                run_fn=run_fn,
            )
        )
    elif resolved_lane == "kernel":
        checks.extend(
            check_kernel_lane(
                target_files,
                receipt_files,
                root,
                require_real=require_real,
                is_clean_full_scan=is_clean_full_scan,
                allow_stale_receipts=allow_stale_receipts,
                run_fn=run_fn,
            )
        )
    elif resolved_lane == "code":
        checks.extend(
            check_code_lane(
                target_files,
                root,
                skip_tests=skip_tests,
                run_fn=run_fn,
            )
        )

    # Enforce kernel receipt staleness in kernel lane AND on any diff/file-scoped run touching kernel_deps
    # (prevents bypassing staleness checks via --lane code/profile on diffs touching non-shader shared_wire files).
    try:
        affected_benchmarks = compute_kernel_affected_scope(target_files, root, base_ref=base_ref)
    except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
        affected_benchmarks = None
        checks.append(
            {
                "id": "affected_benchmarks_scope",
                "status": "fail",
                "message": f"Failed to compute affected benchmark scope (fail-closed): {exc}",
                "fix": "Fix invalid models/catalog.json kernel_deps / kernel_dep_roles configuration.",
            }
        )
    if affected_benchmarks is not None and (
        resolved_lane == "kernel" or (not is_clean_full_scan and affected_benchmarks.get("affected_quants"))
    ):
        aq = affected_benchmarks["affected_quants"]
        am = affected_benchmarks["affected_models"]
        ar = [r["path"] for r in affected_benchmarks["affected_receipts"]]
        cc = affected_benchmarks.get("change_class", "unknown")
        n_recert = len(affected_benchmarks.get("recert_required_receipts") or [])
        n_ga = len(affected_benchmarks.get("golden_and_anchor_check_receipts") or [])
        checks.append(
            {
                "id": "affected_benchmarks_scope",
                "status": "pass",
                "informational": True,
                "message": (
                    f"Affected benchmark scope (informational): change_class={cc}, "
                    f"quants={aq or ['none']}, models={len(am)}, receipts={len(ar)} "
                    f"(recert={n_recert}, golden_anchor={n_ga})."
                ),
                "details": affected_benchmarks,
            }
        )
        checks.append(
            check_kernel_receipt_staleness(
                affected_benchmarks,
                root,
                allow_stale_receipts=allow_stale_receipts,
            )
        )

    summary = {"pass": 0, "fail": 0, "warn": 0, "skipped": 0}
    for c in checks:
        st = c["status"]
        if st == "pass":
            summary["pass"] += 1
        elif st == "fail":
            summary["fail"] += 1
        elif st == "warn":
            summary["warn"] += 1
        else:
            summary["skipped"] += 1

    payload: dict[str, Any] = {
        "ok": summary["fail"] == 0,
        "lane": resolved_lane,
        "lane_requested": lane,
        "strict_tools": strict_tools,
        "repo_root": str(root),
        "target_files": [_rel_display(p, root) for p in target_files],
        "checks": checks,
        "summary": summary,
    }
    if affected_benchmarks is not None:
        payload["affected_benchmarks"] = affected_benchmarks
    return payload


def format_preflight_human(res: dict[str, Any]) -> str:
    s = res["summary"]
    status_str = "PASS" if res["ok"] else "FAIL"
    lines = [
        f"HybridAFD Pre-Flight [{status_str}] — lane={res['lane']} "
        f"(pass:{s['pass']} fail:{s['fail']} warn:{s['warn']} skip:{s['skipped']})"
    ]
    for c in res["checks"]:
        tag = c["status"].upper().ljust(20)
        lines.append(f"  {tag} {c['id']}: {c['message']}")
        if c.get("fix") and c["status"] in ("fail", "warn", "skipped_missing_tool"):
            lines.append(f"                       Fix: {c['fix']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tools/preflight.py",
        description="HybridAFD shared pre-flight, linting, privacy/hygiene, and 4-lane gate verifier.",
    )
    ap.add_argument("--lane", choices=LANES, default="auto", help="Contribution lane (default: auto)")
    ap.add_argument("--files", nargs="+", action="extend", default=None, help="Specific file(s) or directories to verify")
    ap.add_argument("--base-ref", default=None, help="Optional git base ref for PR diff discovery")
    ap.add_argument("--strict-tools", action="store_true", help="Fail if optional external linters (ruff, shellcheck, zig) are missing")
    ap.add_argument("--require-real", action="store_true", help="Require rig.simulated == false for all checked receipts")
    ap.add_argument("--skip-tests", action="store_true", help="Skip unittest execution on code lane")
    ap.add_argument(
        "--allow-stale-receipts",
        action="store_true",
        help="Waive kernel-lane stale receipt hard-fail (downgrades to WARN; also via HYBRIDAFD_ALLOW_STALE_RECEIPTS=1)",
    )
    ap.add_argument("--model", action="append", default=None, help="Specific catalog model slug(s) to dry-run on profile lane")
    ap.add_argument("--repo-root", default=None, help="Override repository root directory")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    res = run_preflight(
        lane=args.lane,
        files=args.files,
        base_ref=args.base_ref,
        strict_tools=args.strict_tools,
        require_real=args.require_real,
        skip_tests=args.skip_tests,
        allow_stale_receipts=args.allow_stale_receipts,
        model_slugs=args.model,
        repo_root=Path(args.repo_root) if args.repo_root else None,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_preflight_human(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
