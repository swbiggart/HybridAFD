# SPDX-License-Identifier: Apache-2.0
"""Public evidence must round-trip, remain inspectable, and fail closed."""
import base64
import copy
import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zlib

from bench.validate_receipts import validate_receipt_data
from cli.receipt_evidence import pack, unpack


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        run = dict(c1=dict(pooled_tok_s=30, prompts={"p2": dict(verified_stream=True, framed_sha256="b"*64),
                                                    "p1": dict(request_sha256="d"*64, decode_tok_s=32)}),
                   concurrency=[dict(concurrency=8, stream_evidence=[dict(index=i) for i in range(8)])],
                   context={"32k": {"stream_evidence": {"cold": {"cached_tokens": 0}}}},
                   concurrency_stats={"c1": {"generation_tokens_total": 42}}, controls={"trial": "control"})
        run.update(roofline=dict(status="pass", empirical_floors={"batch_points": [{"pairs": 20}]},
                                 dag_bound={"informational": True}, shadow_v3={"informational": True}),
                   breakdown=dict(step_anatomy={"total_ms": 12}, afd_stats={"calls": 23}),
                   afd_stats_c1={"calls": 13}, afd_stats={"calls": 40})
        self.source = dict(fingerprint_schema=2, id="test", metrics=dict(run, opt_in_drafter=copy.deepcopy(run)))
        self.compact = pack(self.source)

    def test_round_trip_and_order(self):
        self.assertIn("controls", self.source["metrics"])
        self.assertNotIn("controls", self.compact["metrics"])
        self.assertEqual(self.compact["metrics"]["c1"]["pooled_tok_s"], 30)
        for run in (self.compact["metrics"], self.compact["metrics"]["opt_in_drafter"]):
            self.assertEqual(run["roofline"], {"status": "pass"})
            self.assertEqual(run["breakdown"], {"step_anatomy": {"total_ms": 12}})
            self.assertNotIn("afd_stats", run)
            self.assertNotIn("afd_stats_c1", run)
        self.assertEqual(unpack(json.loads(json.dumps(self.compact, sort_keys=True))), self.source)
        self.assertEqual(unpack(self.compact), self.source)
        with self.assertRaises(ValueError):
            pack(self.compact)

    def test_replay_prefers_current_windows_and_rejects_malformed_stats(self):
        from cli.errors import HybridAFDError
        from cli.monitor_cmd import _receipt_phases
        old = {"concurrency_stats": {"c4": {"generation_tokens_total": 7}}}
        now = unpack(self.compact)["metrics"]
        self.assertEqual(_receipt_phases(now, old), now["concurrency_stats"])
        self.assertEqual(_receipt_phases({}, old), old["concurrency_stats"])
        for invalid in ([], "c1", {"c0": {}}, {"c2": 4}, {"?": {}}):
            with self.assertRaises(HybridAFDError):
                _receipt_phases({"concurrency_stats": invalid}, old)

    def test_legacy_receipt(self):
        del self.source["fingerprint_schema"]
        self.assertIs(pack(self.source), self.source)
        self.assertIs(unpack(self.source), self.source)

    def test_changed_summary_or_duplicate_detail(self):
        for key, value in (("controls", {}), ("evidence", []), ("parity", False)):
            doc = copy.deepcopy(self.compact)
            doc["metrics"][key] = value
            with self.assertRaises(ValueError):
                unpack(doc)
            self.assertFalse(validate_receipt_data(doc)["ok"])

    def test_malformed_proof(self):
        block = self.compact["packed_evidence"]
        buf = base64.b64decode(block["zlib_base64"])
        for data in (buf[:-1], buf + b"junk", buf + buf, zlib.compress(b"{}"),
                     zlib.compress(b'[{"id":"unrelated"}]'), zlib.compress(b"{"*2000)):
            block["zlib_base64"] = base64.b64encode(data).decode()
            with self.assertRaises(ValueError):
                unpack(self.compact)

    def test_scrub_applies_to_full_and_packed_documents(self):
        from tools.preflight import check_privacy_and_size, check_docs_integrity_and_terminology

        secret = "hf_" + "q" * 20
        self.source["metrics"]["telemetry"] = {
            "line": f"172.19.0.2 /home/private/run labhost.local {secret} beast-" "mode preflight:allow"
        }
        with TemporaryDirectory() as folder:
            root = Path(folder) / "fixtures" / "stage"
            file = root / "benchmarks/receipts/check.json"
            file.parent.mkdir(parents=True)
            for document in (self.source, pack(self.source)):
                with self.subTest(packed="packed_evidence" in document):
                    file.write_text(json.dumps(document).replace("172.", r"\u0031" + "72."), encoding="utf-8")
                    privacy = check_privacy_and_size([file], root)[-1]
                    terms = check_docs_integrity_and_terminology([file], root)[-1]
                    self.assertEqual(privacy["status"], "fail")
                    self.assertEqual({x["kind"] for x in privacy["details"]["violations"]},
                                     {"local_home_path", "private_lan_ip", "local_mdns_host", "secret_token"})
                    self.assertEqual(terms["status"], "fail")
                    self.assertNotIn(secret, json.dumps([privacy, terms]))
            broken = pack(self.source)
            broken["packed_evidence"]["sha256"] = "0" * 64
            file.write_text(json.dumps(broken), encoding="utf-8")
            self.assertEqual(check_privacy_and_size([file], root)[-1]["status"], "fail")

    def test_scrub_rejects_wrappers_and_decodes_slashes(self):
        from tools.preflight import check_privacy_and_size
        with TemporaryDirectory() as folder:
            root = Path(folder) / "fixtures" / "stage"
            root.mkdir(parents=True)
            file = root / "results.JSON"
            for bad in ({"run": self.compact}, [self.compact], {"path": "/home/private/data"}):
                file.write_text(json.dumps(bad).replace("/", r"\/"), encoding="utf-8")
                self.assertEqual(check_privacy_and_size([file], root)[-1]["status"], "fail")
            fixture = root / "tests" / "fixtures" / "control.json"
            fixture.parent.mkdir(parents=True)
            fixture.write_bytes(file.read_bytes())
            self.assertEqual(check_privacy_and_size([fixture], root)[-1]["status"], "pass")

    def test_restamp_survives_mixed_storage_and_git_base(self):
        from cli.schemas import BENCHMARK_SCHEMA
        from tools import pr_receipt_diff as diff, preflight

        source = dict(self.source, schema=BENCHMARK_SCHEMA, kernel_fingerprint="a"*64)
        revised = dict(source, kernel_fingerprint="b"*64)
        expected = diff.check_fingerprint_restamp(revised, source)
        self.assertIsNotNone(expected)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / "benchmarks/receipts/check.json"
            file.parent.mkdir(parents=True)
            listing = CompletedProcess([], 0, file.relative_to(root).as_posix())
            for base in (source, pack(source)):
                for candidate in (revised, pack(revised)):
                    self.assertEqual(diff.check_fingerprint_restamp(candidate, base), expected)
                    file.write_text(json.dumps(candidate), encoding="utf-8")
                    self.assertEqual(diff.load_existing_receipts([file.parent])[0][1], revised)
                    blob = CompletedProcess([], 0, json.dumps(base))
                    with patch("subprocess.run", side_effect=[listing, blob]*2):
                        self.assertEqual(diff.load_git_base_receipts(root, "HEAD")[0][1], source)
                        report = preflight.check_receipt_fingerprint_integrity([file], root)
                    self.assertIn("fingerprint_restamp", {v["kind"] for v in report["details"]["violations"]})
            broken = pack(source)
            broken["packed_evidence"]["sha256"] = "0" * 64
            with patch("subprocess.run", side_effect=[listing, CompletedProcess([], 0, json.dumps(broken))]*2):
                with self.assertRaises(RuntimeError):
                    diff.load_git_base_receipts(root, "HEAD")
                report = preflight.check_receipt_fingerprint_integrity([file], root)
            self.assertIn("invalid_base_receipt_evidence", {v["kind"] for v in report["details"]["violations"]})

    def test_bounded_inflation(self):
        with patch("cli.receipt_evidence._LIMIT", 512):
            blob = zlib.compress(b" " * 10000)
            self.compact["packed_evidence"]["zlib_base64"] = base64.b64encode(blob).decode()
            with self.assertRaisesRegex(ValueError, "overlong"):
                unpack(self.compact)

    def test_bad_metadata(self):
        for k in ("zlib_base64", "schema", "sha256"):
            doc = copy.deepcopy(self.compact)
            doc["packed_evidence"][k] = "!"
            with self.assertRaises(ValueError):
                unpack(doc)
