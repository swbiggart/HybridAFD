"""Regression thresholds, like-for-like measurements and full parity evidence."""
from __future__ import annotations

from copy import deepcopy
import argparse
import io
import hashlib
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from bench import launch_history
from bench import regression_budget as budget
from bench import run_bench
from bench import validate_receipts as validator


ROOT = Path(__file__).resolve().parents[1]


def native_window(sample):
    """Twelve decode windows, eight with two lanes. Ten remote layers."""
    sample["config"]["remote_layers"] = 10
    sample["topology"]["links"] = [{"from": "gpu0", "to": "mac0", "link_gbps": 100, "rtt_us": 30}]
    m = sample["metrics"]
    m["schedule_family"] = "staggered_2mb_cabi"
    c = m["concurrency_stats"]["c1"]
    c.update(local_layers=20, total_layers=30, pingpong_calls=8, us_mac_gpu=36000, us_mac_wall=39000,
             us_wire_rtt=48000, us_l0_to_k=120000, us_rtx_upper_only=60000, us_upper_total=2310000,
             us_lm_head=60000, us_dspark=10000)
    m["breakdown"].update(
        nonadditive=True, rpc_count=200, avg_mac_gpu_us=180, avg_mac_wall_us=195, avg_wire_rtt_us=240, avg_net_us=45,
        step_anatomy=dict(c1_step_ms=2500/12, c1_coord_local_ms=250/12, remote_rpc_ms=4,
                          worker_gpu_ms=3, worker_wall_ms=3.25, wire_net_ms=.75, wire_host_ms=1,
                          tokens_per_step=207/12, avg_rows_per_window=2, pingpong_calls=8,
                          l0_to_k_ms=10, rtx_upper_only_ms=5, upper_total_ms=2310/12, lm_head_ms=5, dspark_ms=10/12))
    m["breakdown"]["workers"][0]["avg_rows_per_window"] = 1.2


def point():
    return {"timing_method": "paired_metal_math_v1", "pairs": 20, "batch": 1,
            "t_mem_copy_us": 150.0, "t_exact_us": 176.0, "gu_us": 106.0, "dc_us": 70.0,
            "t_relaxed_us": 170.0, "relaxed_gu_us": 100.0, "relaxed_dc_us": 70.0,
            "exact_bf16_pct": 100.0, "max_ulp": 0}


def fixture():
    return {
        "schema": "hybridafd.benchmark.v1", "quant_family": "fp8",
        "rig": {"id": "fixture", "mode": "hybrid"},
        "engine": {"precision": "exact"}, "config": {"local_layers": 20, "ep_world": 2},
        "metrics": {
            "c1": {"pooled_tok_s": 100, "prompts": {"p": {
                "sha256": "a" * 64, "undrafted_sha256": "a" * 64, "exact": True}}},
            "concurrency": [{"concurrency": 8, "succeeded": 8, "agg_method": "wall", "agg_tok_s": 100,
                             "min_completion_tokens": 256, "max_completion_tokens": 256,
                             "total_out_tokens": 2048, "total_decode_tokens": 2040}],
            "context": {"32k": {"prompt_tokens": 32123, "cold_ttft_s": 1.0, "warm_ttft_s": 0.1,
                               "request_sha256": "f" * 64, "cold_warm_exact": True, "cold_sha256": "b" * 64, "warm_sha256": "b" * 64}},
            "memory": {"nodes": [{"node_id": "m0", "kind": "metal", "peak_gib": 100},
                                 {"node_id": "m1", "kind": "metal", "peak_gib": 100}],
                       "swap_delta_mb": 0.0, "swap_growth_mb": 0.0},
            "parity": {"status": "exact", "matched": "1/1", "exact_vs_undrafted": True},
        },
    }


class RegressionBudgetTests(unittest.TestCase):
    def test_memory_replay_requires_same_counter_and_active_slots(self):
        peak = 70 * 2**30 + 256
        gib = peak / 2**30
        node = dict(kind="metal", peak_source="process lifetime physical footprint",
                    phys_peak_gib=gib, peak_gib=gib, cap_gib=96)
        run = dict(memory=dict(nodes=[node], mac_phys_footprint_peak_bytes=peak,
                               mac_phys_footprint_peak_gb=gib),
                   concurrency=[dict(concurrency=8, succeeded=8, agg_method="wall", peak_active_streams=8)])
        budget._check_replay_peak(run)
        for container, field, value in ((node, "peak_source", "sampled"), (node, "peak_gib", 70),
                                        (node, "phys_peak_gib", 70), (node, "cap_gib", 70),
                                        (run["memory"], "mac_phys_footprint_peak_bytes", peak - 1),
                                        (run["concurrency"][0], "peak_active_streams", 4)):
            with self.subTest(field=field), patch.dict(container, {field: value}), self.assertRaises(ValueError):
                budget._check_replay_peak(run)

    def setUp(self):
        self.ref = fixture()
        self.sample = deepcopy(self.ref)
        self.metrics = self.sample["metrics"]

    def report(self):
        return budget.compare(self.ref, self.sample)

    def test_thresholds_are_strict_before_rounding(self):
        for obj, key, boundary, worse in (
            (self.metrics["c1"], "pooled_tok_s", 97, 96.99999999),
            (self.metrics["concurrency"][0], "agg_tok_s", 95, 94.99),
            (self.metrics["context"]["32k"], "cold_ttft_s", 1.05, 1.0501),
            (self.metrics["context"]["32k"], "warm_ttft_s", 0.105, 0.10501),
            (self.metrics["memory"]["nodes"][1], "peak_gib", 103, 103.001),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = boundary
                self.assertEqual(self.report()["status"], "pass")
                obj[key] = worse
                report = self.report()
                self.assertEqual(report["status"], "investigate")
                self.assertEqual(len(report["investigations"]), 1)
                self.assertIn(key, report["investigations"][0]["metric"])
                obj[key] = old

    def test_node_identity_and_invalid_or_missing_measurements(self):
        self.metrics["memory"]["nodes"].reverse()
        self.assertEqual(self.report()["status"], "pass")
        for value in (None, 0, -1, True, float("nan"), float("inf"), "102"):
            with self.subTest(value=value):
                self.metrics["memory"]["nodes"][0]["peak_gib"] = value
                self.assertEqual(self.report()["status"], "fail")
        self.metrics["memory"]["nodes"].pop(0)
        self.assertEqual(self.report()["status"], "fail")

    def test_comparability(self):
        for field, key, value in (("rig", "id", "different"), ("config", "local_layers", 23),
                                  ("config", "ep_world", 1), ("engine", "precision", "lossy")):
            candidate = deepcopy(self.ref)
            candidate[field][key] = value
            self.assertEqual(budget.compare(self.ref, candidate)["status"], "fail")
        self.metrics["concurrency"].append(deepcopy(self.metrics["concurrency"][0]))
        self.assertEqual(self.report()["status"], "fail")

    def test_reference_identity_allows_only_the_retired_version_label_and_notes(self):
        self.ref["engine"]["runner"] = "hybridafd serve --standalone (v0.3.0)"
        self.ref["rig"]["simulated"] = {"notes": "historical observation", "cap_gib": 32}
        self.sample["engine"]["runner"] = "hybridafd serve --standalone"
        self.sample["rig"]["simulated"] = {"cap_gib": 32}
        self.assertEqual(self.report()["status"], "pass")
        self.sample["engine"]["runner"] = "custom"
        self.assertEqual(self.report()["status"], "fail")
        self.sample["engine"]["runner"] = "hybridafd serve --standalone"
        self.sample["rig"]["simulated"]["cap_gib"] = 96
        self.assertEqual(self.report()["status"], "fail")

    def test_any_swap_or_failed_parity_is_fatal(self):
        for section, key, value in (
            ("memory", "swap_delta_mb", 1e-10), ("memory", "rank1_swap_delta_mb", 0.001),
            ("memory", "max_mid_pass_growth_bytes", 1), ("memory", "swap_growth_mb", True),
            ("parity", "status", "partial"), ("parity", "matched", "6/7"),
            ("parity", "exact_vs_undrafted", False), ("parity", "nvme_vs_rtx_ram_exact", False),
        ):
            with self.subTest(key=key):
                current = deepcopy(self.sample)
                current["metrics"][section][key] = value
                self.assertEqual(budget.compare(self.ref, current)["status"], "fail")
        self.metrics["context"]["32k"]["cold_warm_exact"] = False
        self.assertEqual(self.report()["status"], "fail")

    def test_optional_drafter_and_unavailable_peak(self):
        self.ref["metrics"]["opt_in_drafter"] = deepcopy(self.ref["metrics"])
        self.assertEqual(self.report()["status"], "fail")
        extra = self.ref["metrics"]["opt_in_drafter"]
        extra.update(id="adaptive", memory={"swap_delta_mb": 0.0, "rss_gib": 64})
        self.metrics["opt_in_drafter"] = deepcopy(extra)
        self.assertEqual(self.report()["status"], "partial")
        cur = self.metrics["opt_in_drafter"]
        cur["c1"]["pooled_tok_s"] = 90
        self.assertEqual(self.report()["investigations"][0]["run"], "opt_in_drafter")
        cur["memory"]["swap_after_mb"] = 0.01
        cur["memory"]["swap_before_mb"] = 0.0
        self.assertEqual(self.report()["status"], "fail")

    def test_legacy_mac_dflash_rss_proves_only_an_upper_bound(self):
        for data in (self.ref, self.sample):
            data["rig"]["mode"] = "standalone_mac"
            optional = deepcopy(data["metrics"])
            optional.update(id="dflash2", memory={"swap_delta_mb": 0.0, "rss_gib": 64.0})
            data["metrics"]["opt_in_drafter"] = optional
        self.assertEqual(self.report()["status"], "partial")
        mem = self.metrics["opt_in_drafter"]["memory"]
        mem.update(rss_peak_bytes=65 << 30, rss_peak_source="darwin_child_maxrss_and_resident_samples")
        r = self.report()
        self.assertEqual(r["status"], "pass")
        self.assertTrue(r["comparisons"][-1]["regression_upper_bound"])
        self.assertLess(r["comparisons"][-1]["reference"], 64 << 30)
        mem["rss_peak_bytes"] = int(64 * 1.03 * 2**30)
        self.assertEqual(self.report()["status"], "investigate")
        mem["rss_peak_bytes"] = 60 << 30
        self.assertEqual(self.report()["status"], "fail")
        mem.update(rss_peak_bytes=64 << 30, rss_peak_source="sample")
        self.assertEqual(self.report()["status"], "fail")

    def test_no_truncated_or_mismatched_parity(self):
        metrics = self.metrics
        self.assertEqual(budget.parity_proof(metrics), [])
        prompt = metrics["c1"]["prompts"]["p"]
        original = prompt.copy()
        for val in ("a" * 16, "a" * 63 + "b", "z" * 64, None):
            prompt["sha256"] = val
            self.assertTrue(budget.parity_proof(metrics))
        prompt.update(original)
        metrics["opt_in_drafter"] = deepcopy(metrics)
        metrics["opt_in_drafter"]["c1"]["prompts"]["p"]["sha256"] = "b" * 64
        self.assertTrue(budget.parity_proof(metrics))
        del metrics["opt_in_drafter"]
        metrics["context"]["32k"]["warm_sha256"] = "c" * 64
        self.assertTrue(budget.parity_proof(metrics))
        self.sample["fingerprint_schema"] = 2
        res = validator.validate_receipt_data(self.sample, is_anchor=False)
        self.assertTrue(any("full SHA-256" in item for item in res["hard_fails"]))

    def test_runner_separates_timings_and_parity(self):
        cfg = {"line_template": "entry {idx}", "cold_question": "entry?", "warm_question": "entry?"}
        ok = {"ok": True, "sha256": "a" * 64, "completion_tokens": 12}
        for q, digest, expected in (("entry?", "a", True), ("entry?", "b", False), ("other?", "b", None)):
            cfg["warm_question"] = q
            with patch.object(run_bench, "stream_openai", side_effect=[ok, dict(ok, sha256=digest * 64)]):
                record = run_bench.run_prefill_pair("http://localhost", "fixture", cfg, "32k", 32768)
            self.assertIs(record["cold_warm_exact"], expected)
            self.assertEqual(len(record["warm_sha256"]), 64)

    def test_paired_parity_cost_requires_independent_measurements(self):
        p = point()
        self.assertEqual(budget.paired_probe_errors([p]), [])
        for key, value in (("timing_method", None), ("pairs", 1), ("pairs", 11), ("max_ulp", 1),
                           ("exact_bf16_pct", 99.99), ("t_mem_copy_us", 0),
                           ("relaxed_gu_us", True), ("t_relaxed_us", p["t_exact_us"])):
            with self.subTest(key=key):
                self.assertTrue(budget.paired_probe_errors([{**p, key: value}]))
        self.assertTrue(budget.paired_probe_errors([p, p]))
        # A genuine tie is possible. Both pairs of component medians must add up.
        p.update(t_relaxed_us=176.0, relaxed_dc_us=76.0)
        self.assertEqual(budget.paired_probe_errors([p]), [])

    def test_per_device_peaks_not_hidden_by_total_and_missing_evidence(self):
        for f in (self.ref, self.sample):
            m = f["metrics"]
            m["memory"]["nodes"][0]["per_gpu_peak_gib"] = [50, 50]
            m["memory"]["host_rss_hwm_gib"] = 1
            m["parity"]["nvme_vs_rtx_ram_exact"] = True
        self.metrics["memory"]["nodes"][0]["per_gpu_peak_gib"] = [48, 52]
        self.metrics["memory"]["host_rss_hwm_gib"] = 1.04
        self.assertEqual(len(self.report()["investigations"]), 2)
        del self.metrics["parity"]["nvme_vs_rtx_ram_exact"]
        self.assertEqual(self.report()["status"], "fail")

    def test_paired_launch_session_and_nonce_length(self):
        cfg = {"line_template": "entry {idx}", "cold_question": "entry?", "warm_question": "entry?"}
        ok = {"ok": True, "sha256": "a" * 64, "completion_tokens": 12}
        def measurement(session):
            return run_bench.run_prefill_pair("http://localhost", "fixture", cfg, "32k", 32768, session=session)
        with patch.object(run_bench, "stream_openai", return_value=ok):
            first, second, third = [measurement(v)["request_sha256"] for v in ("0"*12, "0"*12, "1"*12)]
            self.assertEqual(first, second)
            self.assertNotEqual(first, third)
            with self.assertRaises(argparse.ArgumentTypeError):
                measurement("arbitrary string")
        row = self.metrics["context"]["32k"]
        row.update(target_tokens=32768, prompt_tokens=row["prompt_tokens"] + 2)
        self.assertEqual(self.report()["status"], "fail")
        del self.ref["metrics"]["context"]["32k"]["request_sha256"]
        self.assertEqual(self.report()["status"], "pass")
        row["prompt_tokens"] += 11
        self.assertEqual(self.report()["status"], "fail")

    def test_cross_drafter_context_must_match_and_be_complete(self):
        self.sample["fingerprint_schema"] = 2
        for f in (self.ref, self.sample):
            f["metrics"]["opt_in_drafter"] = deepcopy(f["metrics"])
        self.assertEqual(self.report()["status"], "pass")
        run = self.metrics["opt_in_drafter"]
        row = run["context"]["32k"]
        row["request_sha256"] = "7" * 64
        self.assertEqual(self.report()["status"], "fail")
        row.update(request_sha256="f"*64, cold_sha256="d"*64, warm_sha256="d"*64)
        self.assertEqual(self.report()["status"], "fail")
        del row["cold_sha256"]
        self.assertEqual(self.report()["status"], "fail")

    def test_window_costs_use_separate_transport_and_endpoint_bounds(self):
        from tests.test_validate_receipts import _base_valid_receipt
        try:
            from bench.gate5_roofline import evaluate_gate5
        except ImportError:
            self.skipTest("bench.gate5_roofline not present in exported tree")
        r = _base_valid_receipt()
        m = r["metrics"]
        b = m["breakdown"]
        c = dict(concurrency=1, telemetry_version=2, delta_valid=True, schedule_family="staggered_2mb_cabi",
                 decode_window_s=2.5, total_decode_tokens=207, window_calls=12, window_rows=24)
        m["concurrency_stats"] = {"c1": c}
        native_window(r)
        self.assertIsNone(validator.native_rpc_intervals(r))  # historical semantics
        r["fingerprint_schema"] = 2
        result = validator.native_rpc_intervals(r)
        self.assertAlmostEqual(result["accounted_ms"], 2500/12)
        self.assertEqual(result["wire_us"], 45)
        wire = dict(wire_bf16_echo_us=20, wire_coalescing_ratio=1)
        gate = evaluate_gate5(r, wire_data=wire, is_anchor=False)
        pathologies = gate["roofline"]["pathologies"]
        self.assertEqual(pathologies["wire_coalescing_ratio"], 2.25)
        self.assertEqual(pathologies["worker_host_us"], 15)
        self.assertEqual(pathologies["wire_basis"], "rpc_minus_endpoint")
        # Old three-digit display fields cannot hide a review trigger.
        floors = r["metrics"]["roofline"]["empirical_floors"]
        floors["dvfs_droop_ratio"] = 1.3501
        r["metrics"]["roofline"]["pathologies"]["dvfs_droop_ratio"] = 1.35
        flagged = evaluate_gate5(r, wire_data=wire, is_anchor=False)
        self.assertIn("dvfs_droop_ratio", [x["check"] for x in flagged["soft_warns"]])
        self.assertNotIn("dvfs_droop_ratio", [x["check"] for x in flagged["hard_fails"]])
        floors["dvfs_droop_ratio"] = 1.02
        for obj, field, value in (
                (b, "nonadditive", False), (b, "avg_mac_wall_us", 233), (b, "rpc_count", 199),
                (b["workers"][0], "node_id", "mac1"), (b["workers"][0], "avg_rows_per_window", 2),
                (b["step_anatomy"], "upper_total_ms", 0), (c, "us_mac_wall", 50000),
                (c, "pingpong_calls", 13), (r["config"], "remote_layers", 9), (c, "window_rows", 18)):
            with self.subTest(field=field):
                old, obj[field] = obj[field], value
                with self.assertRaises(ValueError):
                    validator.native_rpc_intervals(r)
                self.assertIn("step_anatomy", [x["check"] for x in
                              evaluate_gate5(r, wire_data=wire, is_anchor=False)["hard_fails"]])
                obj[field] = old
        # Changing the actual echo, even with a supplied passing ratio, must trip the existing gate.
        wire["wire_bf16_echo_us"] = 10
        self.assertIn("wire_coalescing_ratio", [x["check"] for x in
                      evaluate_gate5(r, wire_data=wire, is_anchor=False)["hard_fails"]])

    def test_paired_scaling_floors_are_independent_and_unrounded(self):
        try:
            from bench.gate5_roofline import evaluate_gate5
        except ImportError:
            self.skipTest("bench.gate5_roofline not present in exported tree")
        from tests.test_validate_receipts import _base_valid_receipt

        def stream(index, n):
            return dict(request_sha256=f"{index:064x}", completion_tokens=n, prompt_tokens=12,
                        verified_stream=True, stream_precision="exact", finish_reason="length",
                        sha256="a" * 64, framed_sha256="b" * 64)

        def create(wall=1.1, decode=.9, target=2):
            r = _base_valid_receipt()
            r["fingerprint_schema"] = 2
            r["config"]["pingpong"] = True
            m = r["metrics"]
            m["c1"] = dict(prompts={"a": dict(stream(1, 101), wall_s=1.2, ttft_s=.2, decode_s=1.)},
                           pooled_tok_s=100)
            m["concurrency"] = []
            stats = m["concurrency_stats"] = dict(c1=dict(concurrency=1, delta_valid=True, total_out_tokens=101,
                                                         total_decode_tokens=100, decode_window_s=1., agg_tok_s=100))
            for c in (2, 4, 8):
                elapsed, span = (wall, decode) if c == target else (.9, .8)
                rate = round(104 / elapsed, 2)
                m["concurrency"].append(dict(
                    concurrency=c, succeeded=c, agg_method="wall", agg_tok_s=rate, agg_wall_tok_s=rate,
                    total_out_tokens=104, total_decode_tokens=104-c, wall_s=elapsed, decode_window_s=span,
                    agg_decode_span_tok_s=round((104-c) / span, 2),
                    stream_evidence=[stream(i, 104 // c) for i in range(c)]))
                stats[f"c{c}"] = dict(concurrency=c, delta_valid=True, agg_tok_s=rate, total_out_tokens=104,
                                      total_decode_tokens=104-c, decode_window_s=span)
            m["roofline"]["scaling"] = validator.concurrency_windows(r)[0]
            return r

        # The card and textual report must use the same two schedules even on a passing row.
        from bench.gate5_roofline import render_markdown_report
        from dashboard.card_svg import render_summary_card_svg
        sample = create()
        report = render_markdown_report(sample, evaluate_gate5(sample, is_anchor=False))
        self.assertIn("| 1 | 84.17 | 1.000× | 100.00 | 1.000× |", report)
        self.assertIn("| 2 | 94.55 | 1.123× | 113.33 | 1.133× |", report)
        svg = render_summary_card_svg(sample)
        for label in ("End-to-end", "Decode", "84.2", "94.5", "113.3", "100.0"):
            self.assertIn(f">{label}</text>", svg)
        self.assertIn("end-to-end · 1.37× vs C=1", svg)
        self.assertIn("Decode 125.0 tok/s · 1.25× vs C=1", svg)
        # The mixed-basis check would fail 94.55 < 100. Both comparable windows improve.
        for r, bases in ((create(), []), (create(1.3), ["wall"]), (create(decode=1.0201), ["decode"]),
                         (create(1.3, 1.1), ["wall", "decode"]), (create(decode=1.02), []),
                         (create(1.3, .8, 8), ["wall"]), (create(1.2, 1.02, 4), ["decode"])):
            rows, problems = validator.check_concurrency_windows(r)
            self.assertEqual(len(problems), len(bases), problems)
            for issue, key in zip(problems, bases):
                self.assertIn(key, issue)
            gate = evaluate_gate5(r, is_anchor=False)
            self.assertEqual(rows, gate["roofline"]["scaling"])
            self.assertEqual(len([e for e in gate["hard_fails"] if e["check"] == "concurrency_scaling"]), len(bases))
        for key in ("wall_s", "agg_decode_span_tok_s", "total_decode_tokens", "agg_wall_tok_s"):
            for invalid in (None, False, float("nan"), -1, 1234):
                r = create()
                r["metrics"]["concurrency"][0][key] = invalid
                self.assertTrue(validator.check_concurrency_windows(r)[1], (key, invalid))
        for key in ("ttft_s", "decode_s", "wall_s"):
            r = create()
            del r["metrics"]["c1"]["prompts"]["a"][key]
            self.assertTrue(validator.check_concurrency_windows(r)[1])
        r = create()
        r["metrics"]["roofline"]["scaling"]["c2"]["wall_ratio"] = True
        self.assertTrue(validator.check_concurrency_windows(r)[1])
        r["metrics"]["concurrency"].pop()
        self.assertTrue(validator.concurrency_windows(r)[1])

    def test_rpc_time_bounds_and_request_stalls(self):
        from tests.test_validate_receipts import _base_valid_receipt
        try:
            from bench.gate5_roofline import evaluate_gate5
        except ImportError:
            self.skipTest("bench.gate5_roofline not present in exported tree")

        # The measured echo is 20 us, so transport is bounded by 50 and total by 230 us.
        for host, net, failed, review in (
            (180, 50, set(), False),
            (180.000001, 49, set(), True),
            (181, 49, set(), True),
            (180.000001, 50, {"combined_residual_us"}, True),
            (10, 50.000001, {"wire_coalescing_ratio"}, False),
            (1820, 40, {"combined_residual_us"}, True),
            (49820, 40, {"combined_residual_us"}, True),
        ):
            with self.subTest(host=host, net=net):
                r = _base_valid_receipt()
                r["fingerprint_schema"] = 2
                m = r["metrics"]
                c = dict(concurrency=1, telemetry_version=2, delta_valid=True,
                         schedule_family="staggered_2mb_cabi", decode_window_s=2.5,
                         total_decode_tokens=207, window_calls=12, window_rows=24)
                m["concurrency_stats"] = {"c1": c}
                native_window(r)
                wall, rtt = 180 + host, 180 + host + net
                upper = max(2310000, int(rtt * 200))
                window_s = max(2.5, (upper + 250000) / 1e6)
                c.update(us_mac_wall=wall * 200, us_wire_rtt=rtt * 200, us_upper_total=upper, decode_window_s=window_s)
                b = m["breakdown"]
                b.update(avg_mac_wall_us=wall, avg_wire_rtt_us=rtt, avg_net_us=net)
                b["workers"][0].update(avg_wall_us=wall, avg_rtt_us=rtt)
                b["step_anatomy"].update(remote_rpc_ms=rtt / 60, worker_wall_ms=wall / 60,
                                         wire_net_ms=net / 60, wire_host_ms=(net + host) / 60,
                                         upper_total_ms=upper / 12000, c1_step_ms=window_s * 1000 / 12)
                # No declared H7 field, as for a second Metal rank.
                gate = evaluate_gate5(r, wire_data=dict(wire_bf16_echo_us=20), write_back=True)
                hard = {e["check"] for e in gate["hard_fails"]}
                self.assertNotIn("step_anatomy", hard)
                self.assertEqual(hard & {"wire_coalescing_ratio", "combined_residual_us"}, failed)
                path = gate["roofline"]["pathologies"]
                self.assertEqual(path["hop_latency_status"] == "investigate", review)
                self.assertEqual(path["combined_residual_us"], round(host + net, 6))
                self.assertEqual((path["transport_limit_us"], path["combined_limit_us"]), (50, 230))
        for bad in (None, 0, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validator.rpc_budget(validator.native_rpc_intervals(r), bad)

    def test_mixed_rpc_lower_bound(self):
        c = dict(rpc_calls=8811, decode_rpc_calls=8382, prefill_rpc_calls=429, rpc_rows=42273,
                 row_buckets=dict(b1=dict(calls=0), b2_4=dict(calls=5049),
                                  b5_16=dict(calls=3696), b17p=dict(calls=66)))
        self.assertEqual(validator.minimum_decode_histogram(c), [(2, 5049), (5, 3333)])
        for key, value in (("rpc_calls", 99), ("rpc_rows", 8811), ("prefill_rpc_calls", 500),
                           ("decode_rpc_calls", 0), ("row_buckets", {"b1": {"calls": 8811}})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validator.minimum_decode_histogram({**c, key: value})
        c["row_buckets"]["b17p"]["calls"] = False
        with self.assertRaises(ValueError):
            validator.minimum_decode_histogram(c)

    def test_zig_overlap_and_inclusive_scopes(self):
        from tests.test_validate_receipts import _base_valid_receipt
        r = _base_valid_receipt()
        r["fingerprint_schema"] = 2
        r["config"]["remote_layers"] = 10
        m = r["metrics"]
        m["schedule_family"] = "two_lane_intra_layer"
        c = dict(concurrency=1, telemetry_version=2, delta_valid=True, schedule_family=m["schedule_family"],
                 remote_layers=10, decode_window_s=.1, total_decode_tokens=48, rpc_calls=220, prefill_rpc_calls=20,
                 decode_rpc_calls=200, rpc_rows=420, decode_rpc_rows=400, avg_decode_mac_gpu_us=180,
                 avg_decode_mac_wall_us=195, avg_decode_wire_rtt_us=240, avg_decode_recv_blocked_us=100)
        m["concurrency_stats"] = {"c1": c}
        b = m["breakdown"]
        b["workers"][0]["avg_rows_per_window"] = 2
        b.update(nonadditive=True, rpc_count=200, avg_mac_gpu_us=180, avg_mac_wall_us=195,
                 avg_wire_rtt_us=240, avg_net_us=45, step_anatomy=dict(
                     c1_step_ms=5, c1_coord_local_ms=4, remote_rpc_ms=2.4, worker_gpu_ms=1.8,
                     worker_wall_ms=1.95, wire_net_ms=.45, wire_host_ms=.6, tokens_per_step=2.4))
        self.assertEqual(validator.native_rpc_intervals(r)["accounted_ms"], 5)
        # The mixed count gives no exact decode mean. Remove the widest
        # calls first even when the payload total would allow larger batches.
        mixed = deepcopy(r)
        cm = mixed["metrics"]["concurrency_stats"]["c1"]
        w = mixed["metrics"]["breakdown"]["workers"][0]
        del cm["decode_rpc_rows"]
        del w["avg_rows_per_window"]
        cm.update(rpc_rows=1_100, row_buckets=dict(b1=dict(calls=0), b2_4=dict(calls=150),
                                                  b5_16=dict(calls=50), b17p=dict(calls=20)))
        w.update(rows_scope="mixed_rpc_rows_only", all_rpc_rows_mean=5)
        self.assertEqual(validator.native_rpc_intervals(mixed)["min_decode_rows_per_rpc"], 2.75)
        try:
            from bench.gate5_roofline import evaluate_gate5
        except ImportError:
            evaluate_gate5 = None
        if evaluate_gate5 is not None:
            pts = [{**point(), "batch": k, "t_exact_us": v} for k, v in ((1, 80), (2, 115), (4, 155))]
            out = evaluate_gate5(mixed, bench_data={"batch_points": pts}, wire_data={"wire_bf16_echo_us": 20},
                                 is_anchor=False)["roofline"]["pathologies"]
            self.assertEqual(out["min_decode_rows_per_rpc"], 2.75)
            self.assertEqual(out["min_decode_exact_us"], 125)
        w["avg_rows_per_window"] = 5
        with self.assertRaisesRegex(ValueError, "decode row count"):
            validator.native_rpc_intervals(mixed)
        c["avg_decode_recv_blocked_us"] = 300
        with self.assertRaisesRegex(ValueError, "blocked receive"):
            validator.native_rpc_intervals(r)
        for key in list(c):
            if "rpc" in key or key.startswith("avg_decode"):
                del c[key]
        c.update(calls=200, rows=400, avg_mac_gpu_us=180, avg_mac_wall_us=195, avg_net_us=45)
        m["c1"]["prompts"] = {"p": {"wall_s": .128}}
        b["step_anatomy"].update(c1_step_ms=6.4)
        self.assertAlmostEqual(validator.native_rpc_intervals(r)["accounted_ms"], 6.4)
        b["step_anatomy"]["remote_rpc_ms"] = 1
        with self.assertRaisesRegex(ValueError, "remote_rpc_ms"):
            validator.native_rpc_intervals(r)

    @staticmethod
    def certified_fixture():
        from tests.test_validate_receipts import _base_valid_receipt
        sample = _base_valid_receipt()
        sample.update(fingerprint_schema=2, engine={"commit": "a"*40})
        metrics = sample["metrics"]
        floors = metrics["roofline"]["empirical_floors"]
        floors["batch_points"] = [point()]
        floors["dvfs"] = dict(cold_median_us=179.52, hot_median_us=178, active_median_us=176,
                              gap_ms=20, pairs=20, keep_hot=True, method="rotated_exact_v3", rotations=8,
                              guarded_block_ratios=[1.02, 1.02], pulse_medians_us=[40.5, 42.5],
                              order="guard_idle_idle_guard", settle_gaps=20,
                              repeat_median_us=165, active_repeat_median_us=165, groups=512, iters=512,
                              guard_median_us=10345, guard_peak_us=212, elapsed_median_us=20100,
                              dispatches_median=61, period_us=50, min_gap_us=1100, window_ms=2000)
        metrics["roofline"].update(dag_bound={"informational": True}, shadow_v3={"informational": True})
        metrics["concurrency"].insert(1, {"concurrency": 4, "agg_tok_s": 138.0})
        metrics["concurrency_stats"] = {
            f"c{c}": dict(concurrency=c, telemetry_version=2, delta_valid=True,
                          schedule_family="staggered_2mb_cabi", decode_window_s=2.5, total_decode_tokens=200,
                          window_calls=12, window_rows=24, generation_tokens_total=208,
                          decode_rounds_total=100, total_out_tokens=208)
            for c in (1, 2, 4, 8)
        }
        metrics["parity"].update(matched="1/1", exact_vs_undrafted=True)
        metrics["c1"]["prompts"]["p1"].update(sha256="b"*64, undrafted_sha256="b"*64)
        for row in metrics["context"].values():
            row.update(request_sha256="c"*64, cold_sha256="d"*64, warm_sha256="d"*64, cold_warm_exact=True)
        def evidence(tokens, prompt=24, response="b"):
            return dict(verified_stream=True, stream_precision="exact", finish_reason="stop",
                        prompt_tokens=prompt, completion_tokens=tokens, framed_sha256="a"*64,
                        request_sha256="c"*64, sha256=response*64)

        metrics["c1"]["prompts"]["p1"].update(evidence(208))
        metrics["concurrency_stats"]["c1"].update(total_decode_tokens=207, agg_tok_s=82.8)
        metrics["c1"]["pooled_tok_s"] = 82.8
        metrics["c1"]["prompts"]["p1"].update(decode_s=2.5, ttft_s=.1, wall_s=2.6)
        native_window(sample)
        metrics["wire"] = dict(wire_bf16_echo_us=30, echo_pairs=4096, source="measured", statistic="median")
        floors.update(wire_bf16_echo_us=30, wire_coalescing_ratio=1.5)
        metrics["roofline"]["pathologies"].update(
            validator.rpc_budget(validator.native_rpc_intervals(sample), 30)[0])
        for row in metrics["concurrency"]:
            c = row["concurrency"]
            row.update(stream_evidence=[dict(evidence(208//c), request_sha256=f"{i:064x}") for i in range(c)],
                       total_out_tokens=208, total_decode_tokens=208-c)
            elapsed = round(208 / row["agg_tok_s"], 4)
            row.update(wall_s=elapsed, agg_wall_tok_s=row["agg_tok_s"], agg_method="wall", succeeded=c,
                       decode_window_s=elapsed-.1, agg_decode_span_tok_s=round((208-c)/(elapsed-.1), 2))
            metrics["concurrency_stats"][f"c{c}"].update(
                total_decode_tokens=208-c, decode_window_s=elapsed-.1, agg_tok_s=row["agg_tok_s"])
        scaling, issues = validator.concurrency_windows(sample)
        assert issues == [], issues
        metrics["roofline"]["scaling"] = scaling
        for row in metrics["context"].values():
            row.update(cold_cached_tokens=0, warm_cached_tokens=row["prompt_tokens"] - 2)
            row["stream_evidence"] = {
                phase: dict(evidence(64, row["prompt_tokens"], "d"), cached_tokens=row[phase + "_cached_tokens"])
                for phase in ("cold", "warm")
            }
        metrics["run_config"] = dict(commit="a"*40, parallel_slots=8, context_len=40960,
                                     thinking_mode="on", drafter_selection="primary", drafts_disabled=False)
        metrics["evidence"] = dict(raw_sha256="1"*64)
        metrics["undrafted_control"] = "reference"
        ref = deepcopy(metrics)
        ref["evidence"]["raw_sha256"] = "2"*64
        ref["run_config"].update(drafter_selection="none", drafts_disabled=True)
        metrics["controls"] = {"reference": ref}
        return sample

    def test_certified_engine_and_budget_cli(self):
        sample = self.certified_fixture()
        metrics = sample["metrics"]
        ref = metrics["controls"]["reference"]
        floors = metrics["roofline"]["empirical_floors"]
        scaling = metrics["roofline"]["scaling"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.json"
            def invoke(*args):
                path.write_text(json.dumps(sample), encoding="utf-8")
                with redirect_stdout(io.StringIO()) as stream:
                    rc = validator.main([str(path), "--json", *args])
                return rc, json.loads(stream.getvalue())
            rc, output = invoke("--certified-engine", "a"*40)
            self.assertEqual(rc, 0, output)
            for basis in ("wall", "decode"):
                row = scaling["c2"]
                for key in (basis + "_tok_s", basis + "_ratio"):
                    original = row[key]
                    row[key] = original + 0.01
                    rc, result = invoke("--certified-engine", "a"*40)
                    self.assertEqual(rc, 1)
                    self.assertIn("concurrency_scaling", str(result))
                    row[key] = original
            for pairs in (0, 1, True, 4095, 4096.0, "4096", None):
                metrics["wire"]["echo_pairs"] = pairs
                self.assertEqual(invoke("--certified-engine", "a"*40)[0], 1, pairs)
            metrics["wire"]["echo_pairs"] = 4096
            rpc = metrics["roofline"]["pathologies"]
            for obj, key in ((rpc, "combined_limit_us"), (rpc, "endpoint_non_gpu_us"),
                             (rpc, "transport_residual_us"), (rpc, "wire_coalescing_ratio"),
                             (metrics["wire"], "wire_bf16_echo_us"), (floors, "wire_bf16_echo_us")):
                keep = obj[key]
                obj[key] += 0.01
                self.assertEqual(invoke("--certified-engine", "a"*40)[0], 1)
                obj[key] = keep
            # Gap investigations stay visible even when rounding hides a
            # crossing in the three-decimal pathology field.
            roof = metrics["roofline"]
            save_ratio = floors["dvfs_droop_ratio"]
            for ratio, exit_code in ((1.35, 0), (1.3501, 2), (1.45, 2)):
                floors["dvfs"]["cold_median_us"] = 176 * ratio
                floors["dvfs_droop_ratio"] = ratio
                roof["status"] = "pass"
                if exit_code:
                    self.assertEqual(invoke("--certified-engine", "a"*40)[0], 1)
                    roof["status"] = "warn"
                rc, output = invoke("--certified-engine", "a"*40)
                self.assertEqual(rc, exit_code, output)
                if exit_code:
                    self.assertEqual(output["results"][0]["warning_gates"], ["dvfs_droop_ratio"])
            roof["status"] = "fail"
            rc, output = invoke("--certified-engine", "a"*40)
            self.assertEqual(rc, 1, output)
            self.assertIn("dvfs_droop_ratio", output["results"][0]["warning_gates"])
            self.assertNotIn("investigation must be visible", str(output))
            floors["dvfs"]["cold_median_us"] = 179.52
            floors["dvfs_droop_ratio"] = save_ratio
            roof["status"] = "pass"
            # Completion order varies. Bind every result to its own request, even at C=8.
            replies = ref["concurrency"][-1]["stream_evidence"]
            replies.reverse()
            self.assertEqual(invoke("--certified-engine", "a"*40)[0], 0)
            for part, key, value in (
                    (replies[0], "sha256", "f"*64), (replies[1], "framed_sha256", "e"*64),
                    (replies[1], "request_sha256", "f"*64), (replies[0], "stream_precision", "approx"),
                    (ref, "concurrency", ref["concurrency"][:-1]), (metrics, "controls", {}),
                    (ref["run_config"], "commit", "d"*40), (ref["run_config"], "drafts_disabled", False),
                    (ref["run_config"], "parallel_slots", 4), (ref["run_config"], "drafter_selection", "primary"),
                    (ref["evidence"], "raw_sha256", "1"*64)):
                previous = part[key]
                part[key] = value
                rc, output = invoke("--certified-engine", "a"*40)
                self.assertEqual(rc, 1, key)
                self.assertIn("parity_integrity", output["results"][0]["failing_gates"])
                part[key] = previous
            opt = deepcopy(metrics)
            opt.pop("controls")
            opt["run_config"]["drafter_selection"] = "dflash2"
            opt["evidence"]["raw_sha256"] = "3"*64
            metrics["opt_in_drafter"] = opt
            budget.check_paired_streams(metrics, "a"*40)
            opt["concurrency"][1]["stream_evidence"][0]["sha256"] = "7"*64
            with self.assertRaisesRegex(ValueError, "C=4"):
                budget.check_paired_streams(metrics, "a"*40)
            del metrics["opt_in_drafter"]
            for run in (ref, metrics):
                run["run_config"]["ple_offload"] = "nvme"
            with self.assertRaises(KeyError):
                budget.check_paired_streams(metrics, "a"*40)
            res = deepcopy(ref)
            res["run_config"].update(ple_offload="rtx_ram", drafter_selection="primary", drafts_disabled=False)
            res["evidence"]["raw_sha256"] = "4"*64
            metrics["controls"]["resident"] = res
            budget.check_paired_streams(metrics, "a"*40)
            res["run_config"]["ple_offload"] = "nvme"
            with self.assertRaisesRegex(ValueError, "resident"):
                budget.check_paired_streams(metrics, "a"*40)
            del metrics["controls"]["resident"]
            for run in (ref, metrics):
                del run["run_config"]["ple_offload"]
            for field, value in (("active_median_us", None), ("hot_median_us", 0), ("pairs", 18),
                                 ("active_median_us", 110), ("hot_median_us", 109), ("gap_ms", 2),
                                 ("keep_hot", False), ("method", "v1"), ("rotations", 1), ("groups", True),
                                 ("elapsed_median_us", 19999), ("guard_median_us", 22000),
                                 ("order", "alternate"), ("settle_gaps", 0),
                                 ("guarded_block_ratios", [1]), ("pulse_medians_us", [1, 0]),
                                 ("active_repeat_median_us", 115), ("repeat_median_us", 0), ("iters", -3)):
                prior = floors["dvfs"][field]
                floors["dvfs"][field] = value
                self.assertEqual(invoke("--certified-engine", "a"*40)[0], 1)
                floors["dvfs"][field] = prior
            streams = metrics["concurrency"][0]["stream_evidence"]
            cold, warm = (metrics["context"]["8k"]["stream_evidence"][k] for k in ("cold", "warm"))
            for stream, key, invalid in ((streams[1], "request_sha256", streams[0]["request_sha256"]),
                                         (warm, "cached_tokens", 0), (cold, "cached_tokens", 1),
                                         (cold, "cached_tokens", False)):
                prior = stream[key]
                stream[key] = invalid
                self.assertEqual(invoke("--certified-engine", "a"*40)[0], 1)
                stream[key] = prior
            for stream in (metrics["c1"]["prompts"]["p1"], metrics["concurrency"][0]["stream_evidence"][1],
                           metrics["context"]["8k"]["stream_evidence"]["warm"]):
                for field, invalid in (("verified_stream", False), ("framed_sha256", "abc"),
                                       ("stream_precision", "approx"), ("completion_tokens", 12)):
                    prev = stream[field]
                    stream[field] = invalid
                    self.assertEqual(invoke("--certified-engine", "a"*40)[0], 1)
                    stream[field] = prev
            removed = metrics["concurrency_stats"].pop("c8")
            rc, output = invoke("--certified-engine", "a"*40)
            self.assertEqual(rc, 1)
            self.assertIn("telemetry_v2", output["results"][0]["failing_gates"])
            for key, value in (("telemetry_version", 1), ("concurrency", 4), ("delta_valid", False),
                               ("schedule_family", "standalone"), ("total_decode_tokens", 0),
                               ("window_calls", 0), ("window_rows", False), ("generation_tokens_total", 209)):
                metrics["concurrency_stats"]["c8"] = {**removed, key: value}
                rc, output = invoke("--certified-engine", "a"*40)
                self.assertEqual(rc, 1, key)
            metrics["concurrency_stats"]["c8"] = removed
            rc, output = invoke("--certified-engine", "c"*40)
            self.assertEqual(rc, 1)
            self.assertIn("engine_identity", output["results"][0]["failing_gates"])
            for key in (None, 1, 2.0, "2"):
                sample["fingerprint_schema"] = key
                rc, output = invoke("--certified-engine", "a"*40)
                self.assertEqual(rc, 1)
            sample["fingerprint_schema"] = 2
            with patch.object(budget, "resolve_base", return_value="c"*40), \
                    patch.object(budget, "reference_text", return_value=json.dumps(sample)), \
                    patch.object(budget, "compare", return_value={
                        "status": "investigate", "hard_failures": [], "unavailable": [], "comparisons": [],
                        "investigations": [{"metric": "test", "run": "primary", "regression_percent": 6.1,
                                              "limit_percent": 5}],
                    }):
                rc, output = invoke("--regression-base", "v0.3.0")
                self.assertEqual(rc, 2, output)
                self.assertFalse(output["ok"])
                self.assertTrue(output["regression_budget"]["requires_review"])
                self.assertEqual(output["regression_budget"]["investigations"], 1)
                self.assertIn("regression_budget", output["results"][0]["warning_gates"])

    def test_historical_launch_recovery_is_content_bound_and_visible(self):
        self.ref.update(id="historical")
        self.ref["engine"].update(version="0.3.0", parallel_slots=4, context_len=36864)
        self.ref["metrics"]["concurrency"][0]["peak_active_streams"] = 8
        raw = json.dumps(self.ref)
        digest = hashlib.sha256(raw.encode()).hexdigest()
        settings = dict(parallel_slots=8, context_len=40960, prompt_cache_gib=2)
        row = dict(profile="historical", engine=settings, capture_sha256="d" * 64, launcher_line=1)
        record = dict(reference="0.3.0", observations={digest: row}, launcher_sha256="a" * 64)
        with patch.object(Path, "read_bytes", return_value=json.dumps(record).encode()):
            corrected, proof = launch_history.observed_launch(raw, self.ref)
            self.assertEqual(proof["recorded"], dict(parallel_slots=4, context_len=36864, prompt_cache_gib=None))
            self.assertEqual(proof["observed"], settings)
            self.assertEqual(proof["reference_sha256"], digest)
            self.assertEqual(self.ref, json.loads(raw))
            self.assertEqual(corrected["metrics"], self.ref["metrics"])
            self.assertEqual(launch_history.observed_launch(raw + " ", self.ref), (self.ref, {}))
            self.assertEqual(budget.compare(corrected, self.ref)["status"], "fail")
            for key in settings:
                other = deepcopy(corrected)
                other["engine"][key] *= 2
                self.assertEqual(budget.compare(corrected, other)["status"], "fail")
            self.assertEqual(budget.compare(corrected, corrected)["status"], "pass")
            new = deepcopy(corrected)
            new["fingerprint_schema"] = 2
            new["metrics"]["run_config"] = dict(settings)
            self.assertEqual(budget.compare(corrected, new)["status"], "pass")
            for key in settings:
                drift = deepcopy(new)
                drift["metrics"]["run_config"][key] *= 2
                self.assertEqual(budget.compare(corrected, drift)["status"], "fail")
        settings["precision"] = 1
        with patch.object(Path, "read_bytes", return_value=json.dumps(record).encode()):
            with self.assertRaisesRegex(ValueError, "unsupported launch field"):
                launch_history.observed_launch(raw, self.ref)

    def test_primary_ple_cannot_diverge_from_profile_label(self):
        for section in ("engine", "config"):
            with self.subTest(section=section):
                base = deepcopy(self.ref)
                base[section]["ple_offload"] = "nvme"
                current = deepcopy(base)
                current["fingerprint_schema"] = 2
                current["metrics"]["run_config"] = {"ple_offload": "nvme"}
                self.assertEqual(budget.compare(base, current)["status"], "pass")
                for wrong in ({}, {"ple_offload": "rtx_ram"}):
                    current["metrics"]["run_config"] = wrong
                    self.assertEqual(budget.compare(base, current)["status"], "fail")

    def test_controlled_memory_uses_exact_bytes_and_retains_published_results(self):
        profile = "standalone_m5max_128g_qwen4_fp8"
        prompts = {str(i): {"sha256": f"{i:016x}"} for i in range(7)}
        node = dict(node_id="m5max", kind="metal", peak_gib=40, cap_gib=96)
        reference = dict(id=profile, metrics=dict(c1=dict(prompts=prompts, pooled_tok_s=73),
                                                 memory=dict(nodes=[node], mac_phys_footprint_peak_gb=40)),
                         engine=dict(parallel_slots=8, context_len=40960, prompt_cache_gib=2, ple_offload="nvme"))
        evidence = dict(recorded=dict(parallel_slots=4), reference_sha256="a" * 64)
        control = dict(reference_sha256="a" * 64, profile=profile, launch=[8, 40960, 2, "nvme"],
                       release_commit="9d7664701f5a2fc96bf75cb6619accb8863c2f3f",
                       control_commit="dc9ed56dd2eb0ced6675160bf105b9c63029b346", peak_active_streams=8,
                       swap_mb=0, metric="process_lifetime_phys_footprint", physical_peak_bytes=50 * 2**30 + 1,
                       continuations={k: v["sha256"] + "d" * 48 for k, v in prompts.items()},
                       report_sha256="1" * 64, benchmark_sha256="2" * 64,
                       samples_sha256="3" * 64, server_sha256="4" * 64)
        target = launch_history._controlled_peak(reference, evidence, control)
        self.assertEqual(node["peak_gib"], 40)
        self.assertEqual(target["metrics"]["c1"], reference["metrics"]["c1"])
        self.assertEqual(target["metrics"]["memory"]["nodes"][0]["peak_gib"], 50 + 2**-30)
        rows = [{"run": name, "metric": "memory.mac_phys_footprint_peak_gb", "candidate": 51}
                for name in ("primary", "opt_in_drafter")]
        launch_history.report_launch({"comparisons": rows}, evidence)
        self.assertEqual(rows[0]["published_reference"], 40)
        self.assertEqual(rows[0]["change_vs_published_percent"], 27.5)
        self.assertNotIn("published_reference", rows[1])
        for key, wrong in dict(peak_active_streams=4, swap_mb=1, continuations={}, samples_sha256="",
                               reference_sha256="0" * 64, physical_peak_bytes=100 * 2**30, launch=[8, 40960, 4, "nvme"],
                               release_commit="d" * 40, control_commit="e" * 40).items():
            with self.assertRaises(ValueError, msg=key):
                launch_history._controlled_peak(reference, evidence, {**control, key: wrong})

    def coordinator_example(self):
        def stream(seed, tokens=24, cached=0):
            return dict(verified_stream=True, stream_precision="exact", finish_reason="length",
                        request_sha256=f"{seed:064x}", prompt_tokens=tokens, completion_tokens=4,
                        cached_tokens=cached, sha256="b" * 64, framed_sha256="c" * 64)
        candidate = fixture()
        candidate["fingerprint_schema"] = 2
        run = candidate["metrics"]
        run["c1"]["prompts"] = {str(i): dict(**stream(i), undrafted_sha256="b" * 64) for i in range(7)}
        run["parity"]["matched"] = "7/7"
        run["concurrency"] = [dict(concurrency=c, total_out_tokens=c * 4, total_decode_tokens=c * 3,
                                   min_completion_tokens=4, max_completion_tokens=4,
                                   stream_evidence=[stream(i + 100) for i in range(c)], succeeded=c,
                                   agg_method="wall", agg_tok_s=100) for c in (2, 4, 8)]
        for k in (8, 32):
            run["context"][f"{k}k"] = dict(run["context"]["32k"], prompt_tokens=k * 1024,
                                           request_sha256=f"{k:064x}", cold_cached_tokens=0, warm_cached_tokens=100,
                                           stream_evidence={"cold": stream(k, k * 1024), "warm": stream(k, k * 1024, 100)})
        old = deepcopy(candidate)
        old.pop("fingerprint_schema")
        old["metrics"]["memory"].update(host_rss_gib=1, host_rss_peak_gib=1)
        control = dict(launch=dict(parallel_slots=8, prompt_cache_gib=2), local_layers=20,
                       request_set_sha256=budget.request_set_sha256(run), process_hwm_bytes=[2**30, 3 * 2**30])
        control["serving_rss_bytes"] = {k: 2**30 for k in ("c1", "c2", "c4", "c8", "end")}
        old["_coordinator_control"] = control
        run["run_config"] = dict(control["launch"], drafts_disabled=False, drafter_selection="primary")
        run["afd_stats"] = dict(host_rss_bytes=2**30, local_layers=20)
        run["concurrency_stats"] = {k: dict(host_rss_bytes=2**30) for k in ("c1", "c2", "c4", "c8")}
        run["memory"].update(host_rss_peak_gib=3.5, host_rss_hwm_gib=4,
                             host_process_hwm_bytes=[2**30, 3 * 2**30], host_process_hwm_gib=[1, 3])
        return old, candidate

    def test_concurrent_lengths_must_match_at_every_level(self):
        # One historical profile used twice the default generation length.
        old, new = self.coordinator_example()
        old.pop("_coordinator_control")
        old["metrics"]["memory"] = deepcopy(new["metrics"]["memory"])
        for sample in (old, new):
            for row in sample["metrics"]["concurrency"]:
                c = row["concurrency"]
                row.update(min_completion_tokens=512, max_completion_tokens=512,
                           total_out_tokens=512*c, total_decode_tokens=511*c)
                for stream in row["stream_evidence"]:
                    stream["completion_tokens"] = 512
        self.assertEqual(budget.compare(old, new)["status"], "pass")
        for index in range(3):
            changed = deepcopy(new)
            row = changed["metrics"]["concurrency"][index]
            c = row["concurrency"]
            row.update(min_completion_tokens=256, max_completion_tokens=256,
                       total_out_tokens=256*c, total_decode_tokens=255*c)
            for stream in row["stream_evidence"]:
                stream["completion_tokens"] = 256
            self.assertIn("changed concurrent", str(budget.compare(old, changed)["hard_failures"]))
        new["metrics"]["concurrency"][0]["stream_evidence"][0]["completion_tokens"] -= 1
        self.assertEqual(budget.compare(old, new)["status"], "fail")

    def test_coordinator_uses_lifetime_and_serving_budgets(self):
        old, candidate = self.coordinator_example()
        run = candidate["metrics"]
        result = budget.compare(old, candidate)
        self.assertEqual(result["status"], "pass", result)
        self.assertEqual({r["metric"] for r in result["comparisons"] if r["metric"].startswith("memory.host")},
                         {"memory.host_rss_hwm_gib", "memory.host_process_hwm_bytes.0",
                          "memory.host_process_hwm_bytes.1", "memory.host_serving_rss_gib",
                          "memory.host_c1_rss_gib", "memory.host_final_rss_gib"})
        run["concurrency_stats"]["c2"]["host_rss_bytes"] += 2**26
        self.assertEqual(budget.compare(old, candidate)["investigations"][0]["metric"], "memory.host_serving_rss_gib")
        run["concurrency_stats"]["c2"]["host_rss_bytes"] = 2**30
        # A 6.25% increase in one process stays below 3% in aggregate.
        run["memory"].update(host_process_hwm_bytes=[2**30 + 2**26, 3 * 2**30],
                             host_process_hwm_gib=[1.0625, 3], host_rss_hwm_gib=4.0625)
        self.assertEqual([r["metric"] for r in budget.compare(old, candidate)["investigations"]],
                         ["memory.host_process_hwm_bytes.0"])

    def test_separate_serving_snapshots_preserve_published_delta(self):
        old, candidate = self.coordinator_example()
        control = old["_coordinator_control"]
        control["serving_rss_bytes"] = {k: 2**30 for k in ("c1", "c2", "c4", "c8")}
        control["serving_rss_bytes"]["end"] = 2**30
        control["serving_rss_bytes"]["c8"] = 2**31
        run = candidate["metrics"]
        run["concurrency_stats"]["c8"]["host_rss_bytes"] = 2**31
        result = budget.compare(old, candidate)
        self.assertEqual(result["status"], "pass")
        peak = next(r for r in result["comparisons"] if r["metric"] == "memory.host_serving_rss_gib")
        self.assertEqual(peak["published_delta_percent"], 100)
        self.assertTrue(peak["published_over_budget"])
        self.assertEqual(peak["regression_percent"], 0)
        self.assertEqual(peak["published_sample_phase"], "after_workload")
        run["afd_stats"]["host_rss_bytes"] += 2**26
        self.assertEqual([x["metric"] for x in budget.compare(old, candidate)["investigations"]],
                         ["memory.host_final_rss_gib"])
        run["afd_stats"]["host_rss_bytes"] = 2**30
        run["concurrency_stats"]["c1"]["host_rss_bytes"] += 2**26
        self.assertEqual(budget.compare(old, candidate)["investigations"][0]["metric"], "memory.host_c1_rss_gib")
        del control["serving_rss_bytes"]["c4"]
        self.assertEqual(budget.compare(old, candidate)["status"], "fail")

    def test_replays_cannot_clear_a_published_cold_miss(self):
        old, candidate = self.coordinator_example()
        control = old["_cold_control"] = deepcopy(old["_coordinator_control"])
        trials = control["trials"] = [
            dict(phase=phase, benchmark_sha256=f"{i:064x}", report_sha256=f"{i+4:064x}", cold_ttft_s={"8k": t})
            for i, (phase, t) in enumerate(zip(("ordered-b", "fresh-c", "fresh-d"), (13, 11, 12)))]
        control["outputs_sha256"] = budget.replay_outputs_sha256(candidate["metrics"])
        control["windows"] = ["8k"]
        old["metrics"]["context"]["8k"]["cold_ttft_s"] = 10
        new = candidate["metrics"]["context"]["8k"]
        new["cold_ttft_s"] = 10.5
        self.assertEqual(budget.compare(old, candidate)["status"], "pass")
        for seconds in (10.500001, 11, 11.55):
            with self.subTest(cold=seconds):
                new["cold_ttft_s"] = seconds
                result = budget.compare(old, candidate)
                self.assertEqual(result["status"], "investigate", result)
                self.assertEqual([r["metric"] for r in result["investigations"]], ["context.8k.cold_ttft_s"])
                miss = result["investigations"][0]
                self.assertTrue(miss["all_replays_over_budget"])
                self.assertFalse(miss["matched_over_budget"])
        row = next(r for r in result["comparisons"] if r["metric"] == "context.8k.cold_ttft_s")
        self.assertEqual((row["reference"], row["matched_reference_s"]), (10, 11))
        self.assertTrue(row["published_over_budget"])
        self.assertEqual(row["matched_regression_percent"], 5)
        other = deepcopy(candidate)
        other["metrics"]["concurrency"][2]["stream_evidence"][0]["sha256"] = "9" * 64
        self.assertEqual(budget.compare(old, other)["status"], "fail")
        new["cold_ttft_s"] = 11.550001
        self.assertEqual(budget.compare(old, candidate)["status"], "investigate")
        new["cold_ttft_s"] = 11
        trials[2]["cold_ttft_s"]["8k"] = 10.5
        self.assertEqual(budget.compare(old, candidate)["status"], "investigate")
        trials[2]["cold_ttft_s"]["8k"] = 12
        new["cold_ttft_s"] = 10
        new["warm_ttft_s"] *= 2
        self.assertEqual(budget.compare(old, candidate)["investigations"][0]["metric"], "context.8k.warm_ttft_s")
        new["warm_ttft_s"] /= 2
        trials[2]["benchmark_sha256"] = trials[0]["benchmark_sha256"]
        self.assertEqual(budget.compare(old, candidate)["status"], "fail")
        trials.pop()
        self.assertEqual(budget.compare(old, candidate)["status"], "fail")

    def test_cold_control_reports_budget_against_the_published_time(self):
        row = dict(reference=13.771, candidate=15.60, investigate=True)
        control = {"trials": [
            dict(phase=phase, benchmark_sha256=f"{i:064x}", report_sha256=f"{i+4:064x}", cold_ttft_s={"8k": t})
            for i, (phase, t) in enumerate(zip(("ordered-b", "fresh-c", "fresh-d"), (14.906, 14.9979, 14.9254)))]}
        budget._cold_replay(row, control, "8k")
        self.assertTrue(row["investigate"] and row["published_over_budget"])
        self.assertTrue(row["all_replays_over_budget"])
        self.assertFalse(row["matched_over_budget"])
        self.assertEqual(row["matched_reference_s"], 14.906)

    def test_coordinator_replay_rejects_mismatched_inputs(self):
        old, candidate = self.coordinator_example()
        run = candidate["metrics"]
        run["concurrency"][2]["stream_evidence"].reverse()
        self.assertEqual(budget.compare(old, candidate)["status"], "pass")
        for target, key, value in (
            (run["run_config"], "prompt_cache_gib", 4), (run["afd_stats"], "local_layers", 22),
            (run["afd_stats"], "host_rss_bytes", 0), (run["memory"], "host_rss_hwm_gib", 3),
            (run["memory"], "host_process_hwm_bytes", [4 * 2**30]),
            (run["c1"]["prompts"]["0"], "request_sha256", "a" * 64),
            (run["concurrency"][0]["stream_evidence"][1], "request_sha256", "a" * 64),
            (run["context"]["8k"], "request_sha256", "a" * 64),
        ):
            with self.subTest(field=key), patch.dict(target, {key: value}):
                self.assertEqual(budget.compare(old, candidate)["status"], "fail")

    def test_rank_accounting_is_limited_to_the_two_nemotron_controls(self):
        sha = "a" * 64
        name = "nemotron3_super_nvfp4_sim2x5090_m5ultra96"
        memory = dict(host_rss_gib=1, host_rss_peak_gib=1)
        base = dict(id=name, engine=dict(version="0.3.0"), rig=dict(mode="hybrid"),
                    metrics=dict(memory=memory, breakdown=dict(afd_stats=dict(local_layers=27))))
        launch = dict(parallel_slots=8, prompt_cache_gib=0.95, context_len=45056, thinking_mode="on",
                      ple_offload=None, pingpong_min_rows=32, pingpong_enabled=True)
        control = dict(profile=name, launch=launch, session="1" * 12, local_layers=27,
                       process_hwm_bytes=[36, 52], reference_sha256=sha, serving_rss_bytes={},
                       metric="linux_process_vmhwm", launcher_line=1017,
                       launcher_sha256="8f8f3c2ef667dd17007dff9116339c4c4bf2395a1989c081e5fc2eb6d24938bd",
                       release_commit="9d7664701f5a2fc96bf75cb6619accb8863c2f3f",
                       control_commit=launch_history._NEMO_CONTROL)
        control.update({k + "_sha256": sha for k in ("request_set", "report", "benchmark", "samples",
                                                     "server", "client", "commands")})
        launch_history._coordinator(base, sha, control)
        for changed in (dict(launcher_line=990), dict(process_hwm_bytes=[88]),
                        dict(control_commit="dc9ed56dd2eb0ced6675160bf105b9c63029b346"),
                        dict(launch={**launch, "pingpong_min_rows": 2})):
            with self.assertRaises(ValueError):
                launch_history._coordinator(base, sha, {**control, **changed})
        qwen = "qwen4-35b-bf16-1x6000-m5ultra-25g-tb5-20261208"
        with self.assertRaises(ValueError):
            launch_history._coordinator({**base, "id": qwen}, sha,
                                        {**control, "profile": qwen, "launcher_line": 965, "process_hwm_bytes": [88]})

    def test_optional_launch_change_is_not_comparable(self):
        optional = deepcopy(self.ref["metrics"])
        optional["run_config"] = dict(parallel_slots=4, context_len=40960, prompt_cache_gib=2, ple_offload="nvme")
        self.ref["metrics"]["opt_in_drafter"] = optional
        self.sample = deepcopy(self.ref)
        self.assertEqual(self.report()["status"], "pass")
        for key in optional["run_config"]:
            self.sample = deepcopy(self.ref)
            del self.sample["metrics"]["opt_in_drafter"]["run_config"][key]
            self.assertIn("changed optional launch", self.report()["hard_failures"][0])

    def test_invalid_refs_and_missing_history_fail_closed(self):
        with self.assertRaises(ValueError):
            budget.resolve_base(ROOT, "--help")
        with self.assertRaises(ValueError):
            budget.reference_text(ROOT, "a" * 40, "../file")
        proc = subprocess.run([sys.executable, "bench/validate_receipts.py", "--regression-base", "not-a-valid-ref-9a5",
                               "--include-baselines", "--json"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(json.loads(proc.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
