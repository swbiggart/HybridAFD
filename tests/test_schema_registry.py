#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-source-of-truth schema registry & fail-closed handshake tests."""
from __future__ import annotations

import copy
import json
import re
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DASH_ROOT = REPO_ROOT / "dashboard"
if DASH_ROOT.is_dir() and str(DASH_ROOT) not in sys.path:
    sys.path.insert(0, str(DASH_ROOT))

from bench import validate_receipts as validate_receipts_mod  # noqa: E402
from cli import catalog as catalog_mod  # noqa: E402
from cli import serve_cmd  # noqa: E402
from cli.errors import HybridAFDError  # noqa: E402
from cli.schemas import (  # noqa: E402
    ALL_SCHEMAS,
    BENCHMARK_SCHEMA,
    CATALOG_SCHEMA,
    LEGACY_RECEIPT_ALLOWLIST,
    TUNING_SCHEMA,
    TUNING_SWEEP_LOG_SCHEMA,
)
try:
    import schema as dash_schema_mod  # type: ignore  # noqa: E402
except ImportError:
    dash_schema_mod = None
from tools import tune_runner  # noqa: E402


# Explicit non-hybridafd internal schema_version files & decoy test fixtures
_EXCLUDED_SCHEMA_VERSION_FILES = frozenset({
    "bench/bench_hybrid_v2_10gbe.py",
    "planner/admission_planner.py",
    "tests/test_admission_planner.py",
    "tests/test_schema_registry.py",
})

_NON_V1_HYBRIDAFD_RX = re.compile(r"hybridafd\.[a-z0-9_]+\.v(?!1\b)[0-9]+")
_NON_V1_BENCHMARK_RX = re.compile(r"hybridafd\.benchmark\.v(?!1\b)[0-9]+")
_RAW_BENCHMARK_LITERAL_RX = re.compile(r"""['"]hybridafd\.benchmark\.v1['"]""")

_IGNORED_DIRS = {
    ".git",
    ".build",
    "__pycache__",
    "third_party",
    ".venv",
    "venv",
    "node_modules",
    "lab",
}


def _iter_repo_text_files(root: Path) -> list[Path]:
    out: list[Path] = []
    text_exts = {".py", ".zig", ".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".mm", ".m", ".metal", ".json", ".md", ".yml", ".yaml", ".js", ".sh"}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in _IGNORED_DIRS for part in rel_parts):
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("docs/assets/"):
            continue
        if p.suffix.lower() in text_exts or p.name == "hybridafd":
            out.append(p)
    return out


def _is_explicit_test_fixture(rel: str) -> bool:
    name = Path(rel).name
    if rel in {
        "tests/test_schema_registry.py",
        "bench/test_gate5_roofline.py",
        "cuda/test_tuning_table.cpp",
        "metal/common/tuning.zig",
        "metal/tune_metal.mm",
    }:
        return True
    if "/fixtures/" in f"/{rel}":
        return False
    return name.startswith("test_") and name.endswith(".py")


class TestSchemaRegistry(unittest.TestCase):
    def test_01_registry_single_source_of_truth_and_artifacts(self) -> None:
        # Every registered schema follows hybridafd.<domain>.v1
        schema_vals = set(ALL_SCHEMAS.values()) if isinstance(ALL_SCHEMAS, dict) else set(ALL_SCHEMAS)
        self.assertGreaterEqual(len(schema_vals), 12)
        self.assertIn(TUNING_SWEEP_LOG_SCHEMA, schema_vals)
        for s in schema_vals:
            self.assertRegex(s, r"^hybridafd\.[a-z0-9_]+\.v1$")

        # Catalog uses "schema": CATALOG_SCHEMA (no "schema_version")
        cat = json.loads((REPO_ROOT / "models" / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(cat.get("schema"), CATALOG_SCHEMA)
        self.assertNotIn("schema_version", cat)

        # Every tuning table uses "schema": TUNING_SCHEMA (no "schema_version")
        tuning_files = sorted((REPO_ROOT / "tuning").glob("*.json"))
        self.assertGreaterEqual(len(tuning_files), 4)
        for tf in tuning_files:
            doc = json.loads(tf.read_text(encoding="utf-8"))
            self.assertEqual(doc.get("schema"), TUNING_SCHEMA, f"{tf.name}: bad schema")
            self.assertNotIn("schema_version", doc, f"{tf.name}: legacy schema_version key")

        # Native tuning parsers/emitters reference TUNING_SCHEMA (v1)
        for rel in ("metal/common/tuning.zig", "metal/tune_metal.mm", "cuda/tuning_table.cuh"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn(TUNING_SCHEMA, txt, f"{rel} missing {TUNING_SCHEMA}")
            self.assertNotIn("hybridafd.tuning.v2", txt, f"{rel} still references hybridafd.tuning.v2")

        # Every receipt JSON minus explicit legacy allowlist has BENCHMARK_SCHEMA
        receipts_dir = REPO_ROOT / "benchmarks" / "receipts"
        all_receipt_jsons = sorted(receipts_dir.glob("*.json"))
        recognized = []
        unrecognized = []
        for rp in all_receipt_jsons:
            if rp.name in LEGACY_RECEIPT_ALLOWLIST:
                continue
            obj = json.loads(rp.read_text(encoding="utf-8"))
            if obj.get("schema") == BENCHMARK_SCHEMA:
                recognized.append(rp.name)
            else:
                unrecognized.append((rp.name, obj.get("schema")))
        self.assertEqual(unrecognized, [], f"Unrecognized receipt schemas: {unrecognized}")
        expected_non_legacy = [p.name for p in all_receipt_jsons if p.name not in LEGACY_RECEIPT_ALLOWLIST]
        self.assertEqual(recognized, expected_non_legacy)
        catalog_receipts = {
            r
            for m in (cat.get("models") or [])
            if isinstance(m, dict)
            for r in (m.get("measured_receipts") or [])
            if isinstance(r, str) and r.startswith("benchmarks/receipts/")
        }
        min_expected = max(
            len(catalog_receipts),
            13 if cat.get("lab_anchor_receipts") else (7 if len(cat.get("models") or []) >= 3 else 4),
        )
        self.assertGreaterEqual(len(recognized), min_expected)

        # Web-dashboard-only schemas are excluded from public cli/schemas.py
        for removed_key in ("snapshot", "telemetry", "dashboard", "benchmarks_catalog"):
            self.assertNotIn(removed_key, ALL_SCHEMAS)

        # Telemetry fixture (if present in lab checkout) carries valid v1 schemas
        fix_path = REPO_ROOT / "dashboard" / "fixtures" / "live_burst_telemetry.json"
        if fix_path.is_file():
            fix = json.loads(fix_path.read_text(encoding="utf-8"))
            self.assertIn(fix.get("schema"), schema_vals)
            self.assertRegex(str((fix.get("snapshot") or {}).get("schema") or ""), r"^hybridafd\.[a-z0-9_]+\.v1$")
            self.assertRegex(str((fix.get("telemetry") or {}).get("schema") or ""), r"^hybridafd\.[a-z0-9_]+\.v1$")

    def test_02_zero_non_v1_schemas_and_zero_raw_benchmark_literals(self) -> None:
        non_v1_hits: list[str] = []
        raw_literal_hits: list[str] = []
        legacy_key_hits: list[str] = []

        for p in _iter_repo_text_files(REPO_ROOT):
            rel = p.relative_to(REPO_ROOT).as_posix()
            try:
                txt = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            # 1. Zero non-v1 hybridafd.benchmark.v* anywhere outside explicit test fixtures
            if rel not in {"bench/test_gate5_roofline.py", "tests/test_schema_registry.py", "cli/schemas.py"}:
                for m in _NON_V1_BENCHMARK_RX.finditer(txt):
                    lno = txt.count("\n", 0, m.start()) + 1
                    non_v1_hits.append(f"{rel}:{lno} -> {m.group(0)}")

            # 2. Zero non-v1 hybridafd.<domain>.v* outside explicit test fixtures & schemas.py
            if not _is_explicit_test_fixture(rel) and rel != "cli/schemas.py":
                for m in _NON_V1_HYBRIDAFD_RX.finditer(txt):
                    lno = txt.count("\n", 0, m.start()) + 1
                    non_v1_hits.append(f"{rel}:{lno} -> {m.group(0)}")

            # 3. Zero raw "hybridafd.benchmark.v1" string literals in *.py outside cli/schemas.py and test_*.py
            if p.suffix == ".py" and rel != "cli/schemas.py" and not p.name.startswith("test_"):
                for m in _RAW_BENCHMARK_LITERAL_RX.finditer(txt):
                    lno = txt.count("\n", 0, m.start()) + 1
                    raw_literal_hits.append(f"{rel}:{lno} -> {m.group(0)}")

            # 4. Zero legacy JSON "schema_version" keys in JSON artifacts outside excluded internal files
            if p.suffix == ".json" and rel not in _EXCLUDED_SCHEMA_VERSION_FILES and p.name not in LEGACY_RECEIPT_ALLOWLIST:
                if '"schema_version"' in txt:
                    legacy_key_hits.append(rel)

        self.assertEqual(non_v1_hits, [], "Found non-v1 hybridafd schema references:\n" + "\n".join(non_v1_hits))
        self.assertEqual(
            raw_literal_hits,
            [],
            "Found raw hybridafd.benchmark.v1 Python literals outside cli/schemas.py:\n" + "\n".join(raw_literal_hits),
        )
        self.assertEqual(legacy_key_hits, [], f"Found legacy schema_version JSON keys: {legacy_key_hits}")

    def test_03_fail_closed_schemas_and_wire_version_handshake(self) -> None:
        # A. Fail-closed catalog schema validation
        cat_raw = json.loads((REPO_ROOT / "models" / "catalog.json").read_text(encoding="utf-8"))
        for bad_schema in (None, "hybridafd.catalog.v0", "hybridafd.catalog.v99"):
            mut = copy.deepcopy(cat_raw)
            if bad_schema is None:
                mut.pop("schema", None)
            else:
                mut["schema"] = bad_schema
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "catalog.json"
                p.write_text(json.dumps(mut), encoding="utf-8")
                with self.assertRaises(catalog_mod.CatalogValidationError):
                    catalog_mod.Catalog.load(p)

        # B. Fail-closed tuning schema validation
        sample_tuning = json.loads((REPO_ROOT / "tuning" / "defaults_mxfp4.json").read_text(encoding="utf-8"))
        for bad_schema in (None, "hybridafd.tuning.v0", "hybridafd.tuning.v99"):
            mut = copy.deepcopy(sample_tuning)
            if bad_schema is None:
                mut.pop("schema", None)
            else:
                mut["schema"] = bad_schema
            errs = tune_runner.validate_tuning_schema(mut)
            self.assertTrue(errs, f"Expected validation errors for tuning schema={bad_schema!r}")

        # C. Fail-closed benchmark receipt schema validation
        for bad_schema in (None, "hybridafd.benchmark.v0", "hybridafd.benchmark.v2", "hybridafd.benchmark.v99"):
            rec = {
                "id": "bad-schema-test",
                "title": "Bad",
                "rig": {"id": "r", "name": "R"},
                "topology": {},
                "config": {},
                "metrics": {},
            }
            if bad_schema is not None:
                rec["schema"] = bad_schema
            if dash_schema_mod is not None:
                errs = dash_schema_mod.validate_benchmark_receipt(rec)
                self.assertTrue(any("schema must be" in e for e in errs), f"Expected schema error for {bad_schema!r}, got {errs}")
            res = validate_receipts_mod.validate_receipt_data(rec)
            self.assertFalse(res.get("ok"), f"Expected validation failure for {bad_schema!r}")

        # D. Fail-closed wire_version != AFD_PROTO_VERSION on AFD_OP_HELLO in cli/serve_cmd.py
        def _run_mock_worker(hello_ver: int, model_info_ver: int) -> int:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]

            def _serve_once() -> None:
                try:
                    conn, _ = srv.accept()
                    with conn:
                        hdr = serve_cmd._recv_exact(conn, serve_cmd.HDR_SIZE)
                        magic, op, _fl, seq, plen = struct.unpack(serve_cmd.HDR_FMT, hdr)
                        if plen:
                            serve_cmd._recv_exact(conn, plen)
                        body = struct.pack(serve_cmd.HELLO_RESP_FMT, 0, hello_ver)
                        conn.sendall(struct.pack(serve_cmd.HDR_FMT, magic, op, 0, seq, len(body)) + body)
                        if hello_ver == serve_cmd.AFD_PROTO_VERSION:
                            hdr2 = serve_cmd._recv_exact(conn, serve_cmd.HDR_SIZE)
                            m2, op2, _fl2, seq2, plen2 = struct.unpack(serve_cmd.HDR_FMT, hdr2)
                            if plen2:
                                serve_cmd._recv_exact(conn, plen2)
                            mi = struct.pack(serve_cmd.MODEL_INFO_FMT, 4096, 1536, 384, 6, 40, 0, 0, model_info_ver)
                            conn.sendall(struct.pack(serve_cmd.HDR_FMT, m2, op2, 0, seq2, len(mi)) + mi)
                except Exception:
                    pass
                finally:
                    srv.close()

            th = threading.Thread(target=_serve_once, daemon=True)
            th.start()
            return port

        # Mismatched AFD_OP_HELLO wire_version=2 must fail closed
        p_hello = _run_mock_worker(hello_ver=2, model_info_ver=1)
        with self.assertRaises(HybridAFDError) as ctx_h:
            serve_cmd.probe_worker_tcp("127.0.0.1", p_hello, magic=serve_cmd.AFD_WIRE_MAGIC, timeout_s=2.0)
        self.assertIn("AFD protocol v2", str(ctx_h.exception))

        # Mismatched AFD_OP_MODEL_INFO wire_version=99 must fail closed
        p_mi = _run_mock_worker(hello_ver=serve_cmd.AFD_PROTO_VERSION, model_info_ver=99)
        with self.assertRaises(HybridAFDError) as ctx_m:
            serve_cmd.probe_worker_tcp("127.0.0.1", p_mi, magic=serve_cmd.AFD_WIRE_MAGIC, timeout_s=2.0)
        self.assertIn("AFD protocol v99", str(ctx_m.exception))


if __name__ == "__main__":
    unittest.main()
