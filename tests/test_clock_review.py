# SPDX-License-Identifier: Apache-2.0
"""Only an exact, reviewed clock investigation can discharge an anchor warning."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench import clock_review as review, validate_receipts as validator
from tests.test_regression_budget import native_window
from tests.test_validate_receipts import _base_valid_receipt
from cli.receipt_evidence import pack
from tools.preflight import _published_clock_warnings


class PublishedClock(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.name = "benchmarks/receipts/synthetic.json"
        probe = "c" * 64
        latest = dict(probe_sha256=probe, pooled=1.45, pulses_us=[30, 70], blocks=[1, 1.9])
        first = dict(latest, probe_sha256="b"*64, pooled=1.49, blocks=[1, 1.98])
        floors = dict(probe_sha256=probe, clock_attempts=[first, latest], dvfs_droop_ratio=1.45,
                      dvfs=dict(guarded_block_ratios=[1, 1.9], pulse_medians_us=[30, 70]))
        self.doc = _base_valid_receipt()
        self.doc.update(fingerprint_schema=2, engine={"commit": "a"*40})
        m = self.doc["metrics"]
        m.update(roofline=dict(empirical_floors=floors, status="warn"), telemetry={"counter": 11})
        m["concurrency_stats"] = {"c1": dict(concurrency=1, telemetry_version=2, delta_valid=True,
                                             schedule_family="staggered_2mb_cabi", decode_window_s=2.5,
                                             total_decode_tokens=207, window_calls=12, window_rows=24)}
        native_window(self.doc)
        self.window(15)
        report = ("| 1.000× | 1.980× | 1.490× | 30.0 | 70.0 |\n"
                  "| 1.000× | 1.900× | 1.450× | 30.0 | 70.0 |\n"
                  "The final interval took longer after idle.\n").encode()
        self.record = dict(schema=review.SCHEMA, engine="a"*40, receipts={self.name: review.identity(self.doc)},
                           report_sha256=review.sha(report))
        row = dict(name=self.name, ok=True, hard_fails=[], waivers=[], failing_gates=[], exit_code=2,
                   warning_gates=["dvfs_droop_ratio"],
                   soft_warns=["dvfs_droop_ratio: investigate 1.4500x after a 20 ms gap (limit 1.35x)"])
        self.outcome = dict(exit_code=2, ok=True, failed=0, checked=1, warned=1, passed=0, results=[row],
                            failures_by_gate={}, warnings_by_gate={"dvfs_droop_ratio": [self.name]})
        self.write(self.name, self.doc)
        self.write(review.REPORT, report)
        self.write("bench/clock_review.py", b"")
        self.pin()

    def window(self, worker):
        m = self.doc["metrics"]
        wall, net = 180 + worker, 45
        rtt = wall + net
        c = m["concurrency_stats"]["c1"]
        c.update(us_mac_wall=wall * 200, us_wire_rtt=rtt * 200)
        b = m["breakdown"]
        b.update(avg_mac_wall_us=wall, avg_wire_rtt_us=rtt, avg_net_us=net)
        b["workers"][0].update(avg_wall_us=wall, avg_rtt_us=rtt)
        b["step_anatomy"].update(remote_rpc_ms=rtt / 60, worker_wall_ms=wall / 60,
                                 wire_net_ms=net / 60, wire_host_ms=(worker + net) / 60)
        m["wire"] = dict(wire_bf16_echo_us=30, echo_pairs=4096, source="measured", statistic="median")
        m["roofline"]["empirical_floors"]["wire_bf16_echo_us"] = 30
        path, _, message = validator.rpc_budget(validator.native_rpc_intervals(self.doc), 30)
        m["roofline"]["pathologies"] = path
        return message

    def pin(self):
        self.write(self.name, self.doc)
        self.record["receipts"][self.name] = review.identity(self.doc)
        line = f"## [{Path(self.name).stem}](../{self.name})\n\nThe worker was waiting on another rank.\n"
        self.record["findings_sha256"] = self.write(review.FINDINGS, line.encode())
        report = review.rpc_report({self.name: review.rpc_observations(self.doc)})
        self.record["rpc_report_sha256"] = self.write(review.RPC_REPORT, report)
        self.seen = self.write(review.RECORD, self.record)

    def write(self, path, data):
        file = self.root / path
        file.parent.mkdir(exist_ok=True, parents=True)
        content = data if isinstance(data, bytes) else json.dumps(data).encode()
        file.write_bytes(content)
        return review.sha(content)

    def check(self, expected=False):
        with patch.object(review, "REVIEWED_RECORDS", frozenset({self.seen})):
            actual = _published_clock_warnings(self.root, json.dumps(self.outcome), [self.name])
        self.assertEqual(actual, [self.name] if expected else [])

    def test_exact_review_and_public_packing(self):
        with patch.object(review, "REVIEWED_RECORDS", frozenset()):
            self.assertEqual(review.published(self.root, self.outcome, [self.name]), [])
        self.check(True)
        packed = pack(self.doc)
        self.assertIn("packed_evidence", packed)
        self.write(self.name, packed)
        self.check(True)
        self.write(review.REPORT, b"changed")
        self.check()

    def test_joint_worker_and_clock_investigations(self):
        row = self.outcome["results"][0]
        row["soft_warns"].append(self.window(181))
        row["warning_gates"].append("hop_latency")
        self.outcome["warnings_by_gate"]["hop_latency"] = [self.name]
        self.pin()
        self.check(True)
        row["soft_warns"].pop()
        self.check()
        row["soft_warns"].append(self.window(181))
        for target in (review.RPC_REPORT, review.FINDINGS):
            self.pin()
            self.write(target, b"replaced")
            self.check()

    def test_worker_only_does_not_clear_hard_limit_or_sparse_echo(self):
        floors = self.doc["metrics"]["roofline"]["empirical_floors"]
        floors["dvfs_droop_ratio"] = 1.01
        floors["dvfs"]["guarded_block_ratios"] = [1.01, 1.01]
        row = self.outcome["results"][0]
        row.update(soft_warns=[self.window(210)], warning_gates=["hop_latency"])
        self.outcome["warnings_by_gate"] = {"hop_latency": [self.name]}
        self.pin()
        self.check(True)
        self.window(210.01)
        with self.assertRaises(ValueError):
            self.pin()
        self.window(181)
        self.doc["metrics"]["wire"]["echo_pairs"] = 4095
        with self.assertRaises(ValueError):
            self.pin()

    def test_bimodal_block_droop_cannot_pass_silently(self):
        try:
            from bench.gate5_roofline import evaluate_gate5
        except ImportError:
            self.skipTest("bench.gate5_roofline not present in exported tree")
        floors = self.doc["metrics"]["roofline"]["empirical_floors"]
        floors["dvfs_droop_ratio"] = 1.02
        floors["dvfs"]["guarded_block_ratios"] = [1.01, 2.82]
        self.doc["metrics"]["roofline"]["status"] = "pass"
        self.write(self.name, self.doc)
        res = validator.validate_receipt_data(self.doc, name=self.name)
        self.assertIn("dvfs_droop_ratio", res["warning_gates"])
        self.assertTrue(any("block droop 2.8200x" in w for w in res["soft_warns"]))
        self.assertTrue(any("roofline status" in f for f in res["hard_fails"]))
        g5 = evaluate_gate5(self.doc, wire_data={"wire_bf16_echo_us": 30, "wire_coalescing_ratio": 1.5}, is_anchor=False)
        self.assertIn("dvfs_droop_ratio", [w["check"] for w in g5["soft_warns"]])

    def test_no_other_warning_or_waiver(self):
        row = self.outcome["results"][0]
        for key, value in (("hard_fails", ["swap"]), ("waivers", ["precision"]),
                           ("soft_warns", row["soft_warns"] + ["another warning"]),
                           ("name", "elsewhere"), ("ok", False), ("exit_code", 0)):
            with self.subTest(key=key):
                old, row[key] = row[key], value
                self.check()
                row[key] = old
        self.outcome["results"].append(deepcopy(row))
        self.check()

    def test_changed_capture_or_self_approval_fails(self):
        self.doc["metrics"]["telemetry"]["counter"] = 13
        self.write(self.name, self.doc)
        self.check()
        self.record["receipts"][self.name] = review.identity(self.doc)
        self.write(review.RECORD, self.record)
        self.check()

    def test_review_requires_both_attempts(self):
        self.doc["metrics"]["roofline"]["empirical_floors"]["clock_attempts"].pop(0)
        self.write(self.name, self.doc)
        self.record["receipts"][self.name] = review.identity(self.doc)
        self.seen = self.write(review.RECORD, self.record)
        self.check()

    def test_single_mac_pingpong_overlap_accounting_and_ep2_exclusion(self):
        # Single-Mac staggered 2-MB ping-pong (e.g. Ergo P16): requires verified
        # single-queue mode (run_config.worker_dual_queue is False) and positive
        # avg_queue_wait_us, deducting provable max(0, wall + gpu - 2*(upper + lm)).
        def make_staggered(n_metal: int, pingpong: int, wall_us: float, gpu_us: float,
                           rtt_us: float, upper_us: float, *, lm_us: float = 38.85,
                           worker_info=None, run_config=None) -> dict:
            steps, remote = 243, 48
            calls = (steps + pingpong) * remote
            scale = 1.0 / (steps * 1000.0)
            us_upper = upper_us * calls
            us_lm = lm_us * calls
            us_rtx = 250.0 * calls
            nodes = [{"id": "cuda0", "kind": "cuda"}] + [
                {"id": f"metal{k}", "kind": "metal"} for k in range(n_metal)
            ]
            c1 = {
                "concurrency": 1, "telemetry_version": 2, "delta_valid": True,
                "schedule_family": "staggered_2mb_cabi",
                "window_calls": steps, "pingpong_calls": pingpong,
                "window_rows": steps * 4, "total_layers": 64, "local_layers": 16,
                "us_mac_gpu": gpu_us * calls, "us_mac_wall": wall_us * calls,
                "us_wire_rtt": rtt_us * calls, "us_upper_total": us_upper,
                "us_rtx_upper_only": us_rtx, "us_l0_to_k": 3_000_000.0,
                "us_lm_head": us_lm, "us_dspark": 1_200_000.0,
                "decode_window_s": 21.0, "total_decode_tokens": steps * 4,
            }
            if worker_info is not None:
                c1["worker_info"] = worker_info
            outside = (3_000_000.0 + us_lm + 1_200_000.0) * scale
            metrics = {
                "schedule_family": "staggered_2mb_cabi",
                "concurrency_stats": {"c1": c1},
                "breakdown": {
                    "kind": "worker_rpc", "nonadditive": True, "rpc_count": calls,
                    "avg_mac_gpu_us": gpu_us, "avg_mac_wall_us": wall_us,
                    "avg_wire_rtt_us": rtt_us, "avg_net_us": rtt_us - wall_us,
                    "workers": [{
                        "node_id": "metal0",
                        "avg_gpu_us": gpu_us, "avg_wall_us": wall_us, "avg_rtt_us": rtt_us,
                        "avg_rows_per_window": (steps * 4) / (steps + pingpong),
                    }],
                    "step_anatomy": {
                        "l0_to_k_ms": 3_000_000.0 * scale, "upper_total_ms": us_upper * scale,
                        "rtx_upper_only_ms": us_rtx * scale, "lm_head_ms": us_lm * scale,
                        "dspark_ms": 1_200_000.0 * scale,
                        "c1_coord_local_ms": outside + us_rtx * scale,
                        "c1_step_ms": 21.0 * 1000.0 / steps,
                        "tokens_per_step": 4.0,
                        "pingpong_calls": pingpong, "avg_rows_per_window": 4.0,
                        "remote_rpc_ms": rtt_us * calls * scale,
                        "worker_gpu_ms": gpu_us * calls * scale,
                        "worker_wall_ms": wall_us * calls * scale,
                        "wire_net_ms": (rtt_us - wall_us) * calls * scale,
                        "wire_host_ms": (rtt_us - gpu_us) * calls * scale,
                    },
                },
            }
            if run_config is not None:
                metrics["run_config"] = run_config
            return {
                "fingerprint_schema": 2,
                "config": {"remote_layers": remote},
                "topology": {"nodes": nodes},
                "metrics": metrics,
            }

        # 1) Single-Mac healthy 94% GPU duty ping-pong clears combined limit cleanly
        #    with conservative envelope (upper_us + lm_head_us) = 771.95 us -> ov = 95.1 us.
        wi_ok = {"avg_queue_wait_us": 253.8}
        rc_sq = {"worker_dual_queue": False}
        t_ep1 = validator.native_rpc_intervals(make_staggered(1, 212, 951.7, 687.3, 1122.1, 733.1, worker_info=wi_ok, run_config=rc_sq))
        self.assertAlmostEqual(t_ep1["overlap_queue_us"], 951.7 + 687.3 - 2.0 * (733.1 + 38.85), places=5)
        fields, fails, warn = validator.rpc_budget(t_ep1, 80.5)
        self.assertEqual(fails, [])
        self.assertAlmostEqual(fields["overlap_queue_us"], 95.1, places=4)
        self.assertAlmostEqual(fields["raw_combined_residual_us"], 434.8, places=4)
        self.assertAlmostEqual(fields["combined_residual_us"], 339.7, places=4)
        self.assertIsNotNone(warn)
        row_md = review.rpc_row(self.name, {
            "pairs": 4096, "echo_us": 80.5, "rtt_us": 1122.1, "wall_us": 951.7, "gpu_us": 687.3,
            **fields, "warning": warn,
        })
        self.assertIn("339.70 / 381.25 (raw 434.80 - 95.10 ov)", row_md)

        # 2) Fail-closed on missing/non-False worker_dual_queue and missing/malformed avg_queue_wait_us.
        for bad_rc in (None, {}, {"worker_dual_queue": True}, {"worker_dual_queue": 0}, {"worker_dual_queue": "false"}):
            t_bad_rc = validator.native_rpc_intervals(make_staggered(1, 212, 951.7, 687.3, 1122.1, 733.1, worker_info=wi_ok, run_config=bad_rc))
            self.assertEqual(t_bad_rc["overlap_queue_us"], 0.0)
        t_no_qw = validator.native_rpc_intervals(make_staggered(1, 212, 951.7, 687.3, 1122.1, 733.1, run_config=rc_sq))
        self.assertEqual(t_no_qw["overlap_queue_us"], 0.0)
        for bad_qw in (-1.0, "bad", True, float("nan")):
            with self.assertRaises(ValueError):
                validator.native_rpc_intervals(make_staggered(1, 212, 951.7, 687.3, 1122.1, 733.1, worker_info={"avg_queue_wait_us": bad_qw}, run_config=rc_sq))

        # 3) Both-lane stall (+330 us/hop) and critical-path stall (+100 us/hop) both fail!
        t_both = validator.native_rpc_intervals(make_staggered(1, 212, 1281.7, 687.3, 1452.1, 1063.1, worker_info=wi_ok, run_config=rc_sq))
        self.assertEqual(t_both["overlap_queue_us"], 0.0)
        _, both_fails, _ = validator.rpc_budget(t_both, 80.5)
        self.assertTrue(any("combined_residual_us" in f for f in both_fails))

        t_crit = validator.native_rpc_intervals(make_staggered(1, 212, 1051.7, 687.3, 1222.1, 833.1, worker_info=wi_ok, run_config=rc_sq))
        self.assertEqual(t_crit["overlap_queue_us"], 0.0)
        _, crit_fails, _ = validator.rpc_budget(t_crit, 80.5)
        self.assertTrue(any("combined_residual_us" in f for f in crit_fails))

        # 4) Violated serial-queue bounds (gpu > envelope or wall > 2*envelope) deny credit (0.0).
        t_bad_gpu = validator.native_rpc_intervals(make_staggered(1, 212, 1100.0, 687.3, 1280.0, 600.0, worker_info=wi_ok, run_config=rc_sq))
        self.assertEqual(t_bad_gpu["overlap_queue_us"], 0.0)
        _, bad_gpu_fails, _ = validator.rpc_budget(t_bad_gpu, 80.5)
        self.assertTrue(any("combined_residual_us" in f for f in bad_gpu_fails))

        t_bad_wall = validator.native_rpc_intervals(make_staggered(1, 212, 1600.0, 687.3, 1770.0, 733.1, worker_info=wi_ok, run_config=rc_sq))
        self.assertEqual(t_bad_wall["overlap_queue_us"], 0.0)

        # 5) worker_info.avg_queue_wait_us caps overlap credit.
        t_qw = validator.native_rpc_intervals(make_staggered(1, 212, 951.7, 687.3, 1122.1, 733.1, worker_info={"avg_queue_wait_us": 50.0}, run_config=rc_sq))
        self.assertAlmostEqual(t_qw["overlap_queue_us"], 50.0, places=5)

        # 6) Multi-Mac EP=2 never subtracts overlap_queue_us (so EP=2 P3 droop still fails).
        t_ep2 = validator.native_rpc_intervals(make_staggered(2, 187, 888.8, 563.0, 1086.3, 760.0, worker_info=wi_ok, run_config=rc_sq))
        self.assertEqual(t_ep2["overlap_queue_us"], 0.0)
        fields2, ep2_fails, _ = validator.rpc_budget(t_ep2, 91.5)
        self.assertNotIn("overlap_queue_us", fields2)
        self.assertTrue(any("combined_residual_us" in f for f in ep2_fails))

        # 7) Non-ping-pong single-Mac never subtracts overlap_queue_us.
        t_nopp = validator.native_rpc_intervals(make_staggered(1, 0, 1417.1, 1236.3, 1607.9, 1868.6, worker_info=wi_ok, run_config=rc_sq))
        self.assertEqual(t_nopp["overlap_queue_us"], 0.0)

        # 8) Payload-scaled line-rate echo delta: verified multi-row gets exact line-rate delta,
        #    while mismatched wire/topology geometry or sub-1Gbps links fail closed to 0.0.
        base_multi = make_staggered(1, 212, 547.94, 339.01, 716.29, 454.16, worker_info=wi_ok, run_config=rc_sq)
        base_multi["topology"]["model"] = {"wire_req_bytes": 10304, "wire_resp_bytes": 10240}
        base_multi["topology"]["links"] = [{"from": "gpu0", "to": "metal0", "link_gbps": 100.0}]
        base_multi["metrics"]["wire"] = {
            "request_bytes": 10304, "response_bytes": 10240, "link_gbps": 100.0,
            "wire_bf16_echo_us": 77.57, "echo_pairs": 4096, "source": "measured", "statistic": "median",
        }
        t_pl = validator.native_rpc_intervals(base_multi)
        rows_per_rpc = base_multi["metrics"]["breakdown"]["workers"][0]["avg_rows_per_window"]
        expected_extra = (rows_per_rpc - 1.0) * (10304 + 10240) * 8.0 / 100e9 * 1e6
        self.assertAlmostEqual(t_pl["payload_extra_us"], expected_extra, places=6)
        f_pl, pl_fails, _ = validator.rpc_budget(t_pl, 77.57)
        self.assertEqual(pl_fails, [])
        self.assertAlmostEqual(f_pl["payload_extra_us"], expected_extra, places=5)
        self.assertIn(f"77.57 (+{expected_extra:.2f})", review.rpc_row(self.name, {
            "pairs": 4096, "echo_us": 77.57, "rtt_us": 716.29, "wall_us": 547.94, "gpu_us": 339.01,
            **f_pl, "warning": None,
        }))

        # Mismatched request_bytes or link_gbps or sub-1Gbps link -> fail closed to 0.0.
        for mutate in (
            lambda d: d["metrics"]["wire"].update(request_bytes=16384),
            lambda d: d["metrics"]["wire"].update(link_gbps=10.0),
            lambda d: (d["metrics"]["wire"].update(link_gbps=0.5), d["topology"]["links"][0].update(link_gbps=0.5)),
            lambda d: d["topology"].pop("model"),
        ):
            bad = deepcopy(base_multi)
            mutate(bad)
            self.assertEqual(validator.native_rpc_intervals(bad)["payload_extra_us"], 0.0)

    def test_identity_matches_lab_and_compact_public_placement_layers(self):
        lab_doc = deepcopy(self.doc)
        lab_doc["topology"] = {
            "placement": {
                "local_layers": 16,
                "policy": "prefix",
                "layers": [{"layer": 0, "local_complete": True, "bits": 8}],
            }
        }
        pub_doc = deepcopy(lab_doc)
        pub_doc["topology"]["placement"].pop("layers")
        self.assertEqual(review.identity(lab_doc), review.identity(pub_doc))
        # Mutating any non-layers placement field must still invalidate identity
        altered = deepcopy(pub_doc)
        altered["topology"]["placement"]["local_layers"] = 17
        self.assertNotEqual(review.identity(lab_doc), review.identity(altered))
        # Input dict must not be mutated
        self.assertIn("layers", lab_doc["topology"]["placement"])
        # Export also strips prompt text_preview snippets from metrics.{c1,opt_in_drafter}.prompts
        lab_doc["metrics"]["c1"] = {
            "prompts": {"p0": {"sha256": "abc", "text_preview": "hello world"}}
        }
        pub_doc["metrics"]["c1"] = {"prompts": {"p0": {"sha256": "abc"}}}
        self.assertEqual(review.identity(lab_doc), review.identity(pub_doc))
        self.assertIn("text_preview", lab_doc["metrics"]["c1"]["prompts"]["p0"])
