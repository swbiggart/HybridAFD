#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CI zero-coupling gate for `packages/fabrictune/`.

Enforces:
  1. AST import scan, C/C++/ObjC++/CUDA `#include` scan, and identifier denylist scan
     across ALL files under `packages/fabrictune/` asserting ZERO references to
     HybridAFD/TensorFold/AFD-specific modules, paths, or identifiers.
  2. Clean-room subprocess execution of `fabrictune` stdlib `unittest` discovery
     from `cwd=/tmp` (outside the repository root).
  3. Toy `SimpleGpuOffloadAdapter` verification that both `fabrictune.placement_plan.v1`
     and `fabrictune.predicted_benchmark.v1` contain zero AFD vocabulary.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "packages" / "fabrictune"
PKG_SRC = PKG_ROOT / "src"
PKG_TESTS = PKG_ROOT / "tests"

DENYLIST_TOKENS = (
    "hybridafd",
    "afd_protocol",
    "engram",
    "local_layers",
    "third_party/tensorfold",
    "models/catalog.json",
    "rtx_ram",
    "l14_nvme",
    "mac_wired",
)

_DENYLIST_RX = re.compile(
    "|".join(re.escape(tok) for tok in DENYLIST_TOKENS),
    re.IGNORECASE,
)
_INCLUDE_RX = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_FORBIDDEN_IMPORT_ROOTS = frozenset({
    "cli",
    "coordinators",
    "dashboard",
    "bench",
    "planner",
    "slicer",
    "tools",
    "hybridafd",
    "tensorfold",
})
_IGNORED_DIR_NAMES = {"__pycache__", ".pytest_cache", "build", "dist", ".egg-info"}
_NATIVE_EXTS = {".c", ".h", ".cpp", ".hpp", ".cc", ".cu", ".cuh", ".m", ".mm", ".metal"}

# Python 3.9+ stdlib allow-list (uses sys.stdlib_module_names on Python 3.10+,
# with an explicit 3.9 fallback set) so accidental third-party imports fail CI.
_PY39_STDLIB_FALLBACK = frozenset({
    "__future__", "abc", "argparse", "array", "ast", "asyncio", "base64", "bisect",
    "builtins", "calendar", "collections", "concurrent", "configparser", "contextlib", "contextvars",
    "copy", "csv", "ctypes", "dataclasses", "datetime", "decimal", "difflib", "enum",
    "errno", "fcntl", "fnmatch", "fractions", "functools", "gc", "getpass", "glob",
    "gzip", "hashlib", "heapq", "hmac", "html", "http", "importlib", "inspect", "io",
    "ipaddress", "itertools", "json", "keyword", "linecache", "locale", "logging",
    "lzma", "math", "mimetypes", "mmap", "multiprocessing", "numbers", "operator",
    "os", "pathlib", "pickle", "pkgutil", "platform", "plistlib", "posix", "posixpath",
    "pprint", "queue", "random", "re", "resource", "runpy", "secrets", "select",
    "selectors", "shlex", "shutil", "signal", "socket", "sqlite3", "ssl", "stat",
    "statistics", "string", "struct", "subprocess", "sys", "sysconfig", "tarfile",
    "tempfile", "textwrap", "threading", "time", "timeit", "tokenize", "traceback",
    "types", "typing", "unicodedata", "unittest", "urllib", "uuid", "warnings",
    "weakref", "xml", "zipfile", "zlib",
})
_ALLOWED_STDLIB_ROOTS = frozenset(getattr(sys, "stdlib_module_names", _PY39_STDLIB_FALLBACK)) | {"__future__"}
_ALLOWED_PACKAGE_IMPORT_ROOTS = _ALLOWED_STDLIB_ROOTS | {"fabrictune"}


def verify_package_isolation(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return a list of zero-coupling violations in `packages/fabrictune/` (empty == PASS)."""
    pkg_root = repo_root / "packages" / "fabrictune"
    if not pkg_root.is_dir():
        return [f"Missing isolated package directory: {pkg_root}"]

    violations: list[str] = []
    forbidden_intel = pkg_root / "src" / "fabrictune" / "data" / "model_intelligence.json"
    if forbidden_intel.exists():
        violations.append(
            f"{forbidden_intel.relative_to(repo_root).as_posix()} [byo_eval] "
            "bundled model_intelligence.json is forbidden under packages/fabrictune/src/fabrictune/data/"
        )
    for p in sorted(pkg_root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(pkg_root).parts
        if any(part in _IGNORED_DIR_NAMES or part.endswith(".egg-info") for part in rel_parts):
            continue
        if p.suffix == ".pyc":
            continue

        rel = p.relative_to(repo_root).as_posix()
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        # 1. Identifier / path denylist scan across ALL text files in packages/fabrictune/
        for m in _DENYLIST_RX.finditer(text):
            lno = text.count("\n", 0, m.start()) + 1
            violations.append(f"{rel}:{lno} [denylist] forbidden reference {m.group(0)!r}")

        # 2. Python AST import isolation check (stdlib + fabrictune only)
        if p.suffix == ".py":
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError as exc:
                violations.append(f"{rel}:{exc.lineno} [syntax] {exc.msg}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in _FORBIDDEN_IMPORT_ROOTS:
                            violations.append(f"{rel}:{node.lineno} [ast_import] forbidden import {alias.name!r}")
                        elif top not in _ALLOWED_PACKAGE_IMPORT_ROOTS:
                            violations.append(
                                f"{rel}:{node.lineno} [non_stdlib_import] disallowed third-party/unknown import {alias.name!r}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top = node.module.split(".", 1)[0]
                        if top in _FORBIDDEN_IMPORT_ROOTS:
                            violations.append(f"{rel}:{node.lineno} [ast_import] forbidden import from {node.module!r}")
                        elif top not in _ALLOWED_PACKAGE_IMPORT_ROOTS:
                            violations.append(
                                f"{rel}:{node.lineno} [non_stdlib_import] disallowed third-party/unknown import from {node.module!r}"
                            )

        # 3. Native C/C++/ObjC++/CUDA #include isolation check
        if p.suffix.lower() in _NATIVE_EXTS:
            for m in _INCLUDE_RX.finditer(text):
                inc = m.group(1)
                if ".." in inc or any(tok in inc.lower() for tok in ("afd", "hybrid", "tensorfold", "proto/")):
                    lno = text.count("\n", 0, m.start()) + 1
                    violations.append(f"{rel}:{lno} [native_include] forbidden #include {inc!r}")

    return violations


class TestPackageIsolation(unittest.TestCase):
    def test_01_ast_include_and_denylist_zero_coupling(self) -> None:
        violations = verify_package_isolation(REPO_ROOT)
        self.assertEqual(
            violations,
            [],
            "Zero-coupling violations detected in packages/fabrictune/:\n" + "\n".join(violations),
        )

    def test_02_isolated_unittest_discovery_from_tmp_cwd(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PKG_SRC.resolve())
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(PKG_TESTS.resolve()),
                "-p",
                "test_*.py",
                "-v",
            ],
            cwd="/tmp",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Isolated /tmp fabrictune unittest failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_03_toy_adapter_placement_and_predicted_benchmark_zero_afd_vocab(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{PKG_SRC.resolve()}{os.pathsep}{PKG_TESTS.resolve()}"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        script = (
            "import json\n"
            "from fabrictune.solver import solve_placement\n"
            "from fabrictune.schemas import validate_placement_plan, validate_predicted_benchmark\n"
            "from test_solver_predictor_pareto import SimpleGpuOffloadAdapter\n"
            "adapter = SimpleGpuOffloadAdapter()\n"
            "cluster = {'nodes': ["
            "  {'id': 'gpu0', 'role': 'accelerator', 'sku_id': 'nvidia_rtx_pro_6000_maxq', "
            "   'ceilings': {'dram_floor_GB_s': 1638.0, 'fp16_tflops': 437.0}, 'host': {'vram_gib': 24.0}},"
            "  {'id': 'cpu0', 'role': 'host_cpu', 'sku_id': 'generic_ddr5_host', "
            "   'ceilings': {'dram_floor_GB_s': 90.0, 'fp16_tflops': 4.0}, 'host': {'ram_gib': 64.0}}"
            "]}\n"
            "fabric = [{'src': 'gpu0', 'dst': 'cpu0', 'link_class': 'pcie', 'bw_bidir_GB_s': 25.0, 'rtt_p50_us': 5.0}]\n"
            "graph = {'repo_id': 'org/toy-32l', 'num_layers': 32, 'layer_gib': 1.0}\n"
            "plan = solve_placement(cluster, fabric, graph, adapter, goal='balanced')\n"
            "assert validate_placement_plan(plan) == []\n"
            "assert validate_predicted_benchmark(plan['predicted_benchmark']) == []\n"
            "print(json.dumps(plan, sort_keys=True))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd="/tmp",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Toy adapter run failed:\n{proc.stderr}")
        serialized = proc.stdout
        parsed = json.loads(serialized)
        self.assertEqual(parsed["schema"], "fabrictune.placement_plan.v1")
        self.assertEqual(parsed["predicted_benchmark"]["schema"], "fabrictune.predicted_benchmark.v1")
        self.assertEqual(parsed["predicted_benchmark"]["source"], "predicted")
        self.assertIsNone(
            _DENYLIST_RX.search(serialized),
            f"Found forbidden AFD vocabulary in toy adapter output: {serialized}",
        )

    def test_04_zero_bundled_model_intelligence_json(self) -> None:
        data_dir = PKG_SRC / "fabrictune" / "data"
        self.assertTrue(data_dir.is_dir(), f"Missing data directory: {data_dir}")
        self.assertFalse(
            (data_dir / "model_intelligence.json").exists(),
            "packages/fabrictune/src/fabrictune/data/model_intelligence.json must NOT exist (Rule 8 pure BYO-eval)",
        )
        entries = sorted(p.name for p in data_dir.iterdir() if p.name != "__pycache__")
        self.assertEqual(entries, ["__init__.py", "host_calibration.json", "hw", "links.json"])


if __name__ == "__main__":
    unittest.main()
