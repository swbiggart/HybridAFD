#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for public benchmark runner (`bench/run_bench.py`) and `bench/prompts.json`."""
from __future__ import annotations

import json
import io
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

from bench import run_bench

REPO_ROOT = Path(__file__).resolve().parent.parent


def _end(handler, prompt, generated, cached=0):
    end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "exact_mode": "exact"}
    totals = {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": generated,
              "total_tokens": prompt + generated, "prompt_tokens_details": {"cached_tokens": cached}}}
    for event in (end, totals):
        handler.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
    handler.wfile.write(b"data: [DONE]\n\n")
    handler.wfile.flush()


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    expected_api_key = "test-key-123"
    seen_prefixes: set[str] = set()

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _check_auth(self) -> bool:
        auth = self.headers.get("Authorization", "")
        if self.expected_api_key and auth != f"Bearer {self.expected_api_key}":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"unauthorized"}')
            return False
        return True

    def do_GET(self) -> None:
        if not self._check_auth():
            return
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "mock-hybridafd-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/afd_stats":
            body = json.dumps({"active": True, "wire_format": "bf16"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        max_toks = int(req.get("max_tokens", 16))
        msgs = req.get("messages") or []
        sys_txt = msgs[0]["content"] if msgs and msgs[0].get("role") == "system" else ""
        prompt_toks = max(16, len(sys_txt.split()) + 16)
        cached = 0
        if sys_txt:
            if sys_txt in self.seen_prefixes:
                cached = max(0, prompt_toks - 16)
            else:
                self.seen_prefixes.add(sys_txt)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        is_comp = self.path == "/v1/completions"
        n_emit = min(max_toks, 8)
        for i in range(n_emit):
            tok = f"t{i} "
            if is_comp:
                ev = {"choices": [{"index": 0, "text": tok}]}
            else:
                ev = {"choices": [{"index": 0, "delta": {"content": tok}}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()
        _end(self, prompt_toks, n_emit, cached)


class TestPublicBenchRunner(unittest.TestCase):
    def test_verified_stream_requires_terminal_exact_usage_and_separate_channels(self):
        from io import BytesIO

        def sample(events, *, done=True, prompt="A", model="m"):
            data = b"".join(b"data: " + json.dumps(ev).encode() + b"\n\n" for ev in events)
            resp = BytesIO(data + (b"data: [DONE]\n\n" if done else b""))
            resp.status = 200
            with patch("http.client.HTTPConnection") as conn:
                conn.return_value.getresponse.return_value = resp
                return run_bench.stream_openai("http://localhost/v1/chat/completions",
                                               {"model": model, "prompt": prompt, "max_tokens": 2})

        first = {"choices": [{"index": 0, "delta": {"reasoning_content": "A", "content": "B"}}]}
        end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "exact_mode": "exact"}
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        count = {"choices": [], "usage": usage}
        good = [first, end, count]
        result = sample(good)
        self.assertTrue(result["verified_stream"])
        same = sample([{"choices": [{"index": 0, "delta": {"content": "AB"}}]}, dict(end, usage=usage)])
        self.assertTrue(same["verified_stream"])
        self.assertEqual(result["sha256"], same["sha256"])
        self.assertNotEqual(result["framed_sha256"], same["framed_sha256"])
        self.assertNotEqual(result["request_sha256"], sample(good, prompt="B")["request_sha256"])
        self.assertEqual(result["request_sha256"], sample(good, model="other")["request_sha256"])
        for errors in (sample(good, done=False), sample([first]*3, done=False), sample([first, count, end])):
            self.assertFalse(errors["verified_stream"])
            self.assertFalse(errors["ok"])
            self.assertIsNone(errors["decode_tok_s"])
        for events in ([first, count], [first, end], good + [count], good + [first],
                       [first, dict(end, exact_mode="approx"), count],
                       [first, end, {"usage": dict(usage, total_tokens=9)}],
                       [first, end, {"usage": dict(usage, completion_tokens=1, total_tokens=4)}]):
            with self.subTest(events=events):
                self.assertFalse(sample(events)["verified_stream"])
        for event in ({"choices": [None]}, {"choices": {}}, {"choices": [{"delta": [1]}]},
                      {"usage": "bad"}, {"usage": dict(usage, cached_tokens=1)},
                      {"usage": dict(usage, prompt_tokens="bad")}, {"usage": {"prompt_tokens_details": 1}}):
            with self.subTest(event=event):
                self.assertFalse(sample([first, end, event])["ok"])

    def test_prompts_json_schema_and_exact_7_c1_prompts(self) -> None:
        doc = json.loads((REPO_ROOT / "bench" / "prompts.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "hybridafd.prompts.v1")
        names = [p["name"] for p in doc["c1_prompts"]]
        self.assertEqual(
            names,
            [
                "quicksort-raw",
                "rust-reverse-words",
                "multiply-17-23",
                "js-debounce-raw",
                "linear-equation",
                "sql-left-join",
                "fishing-village",
            ],
        )
        self.assertGreaterEqual(len(doc["concurrency_prompts"]), 8)
        self.assertIn("copy_rewrite_verification", doc)

    def test_run_bench_end_to_end_against_mock_openai(self) -> None:
        _MockOpenAIHandler.seen_prefixes = set()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            args = run_bench.build_parser().parse_args([
                "--url", f"http://127.0.0.1:{port}",
                "--api-key", "test-key-123",
                "--quick",
                "--max-tokens", "8",
                "--no-warmup",
                "--verify-copy-rewrite",
                "--quant", "bf16", "--remote-quant", "fp8", "--model-family", "qwen4",
                "--chip", "sm_120", "--chip", "apple_m5_ultra",
            ])
            res = run_bench.run_suite(args)
            self.assertEqual(res["model"], "mock-hybridafd-model")
            from tools.affected_benchmarks import compute_kernel_fingerprint
            union = compute_kernel_fingerprint("bf16", remote_quant="fp8", mode="hybrid",
                                               model_family="qwen4", chips=args.chip)
            self.assertEqual(res["fingerprint_schema"], 2)
            self.assertEqual(res["provenance"]["remote_quant_family"], "fp8")
            for field in ("kernel_fingerprint", "numerics_fingerprint", "performance_fingerprint"):
                expected = union["short_" + field.removeprefix("kernel_")]
                self.assertEqual(res[field], expected)
                self.assertEqual(res["provenance"][field], expected)
            self.assertGreater(res["c1"]["pooled_tok_s"], 0.0)
            self.assertEqual(len(res["c1"]["prompts"]), 3)
            self.assertEqual([c["concurrency"] for c in res["concurrency"]], [2, 4])
            self.assertEqual(len(res["prefill"]), 1)
            self.assertGreater(res["prefill"][0]["warm_cached_tokens"], 0)
            self.assertIn("copy_rewrite", res["internal_checks"])
            self.assertTrue(res["afd_stats"]["active"])
            summary = run_bench.format_human(res)
            self.assertIn("C=1 Pooled Decode", summary)
            self.assertIn("Prefill 4K", summary)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_partial_or_divergent_run_cannot_report_success(self):
        args = run_bench.build_parser().parse_args([
            "--url", "http://127.0.0.1:1", "--model", "fixture", "--context", "8k",
            "--concurrency", "8", "--no-warmup",
        ])
        c1 = {"ok": True, "verified_stream": True, "completion_tokens": 5, "decode_s": 0.4, "decode_tok_s": 10}
        pf = {"label": "8K", "cold_ok": True, "warm_ok": True, "cold_warm_exact": True}
        pf["stream_evidence"] = {"cold": c1, "warm": c1}
        c8 = {"concurrency": 8, "succeeded": 8, "stream_evidence": [c1] * 8}
        for bad in ("none", "c1", "c8", "parity", "unverified"):
            responses = [c1] * 7
            if bad == "unverified":
                responses[0] = dict(c1, verified_stream=False)
            if bad == "c1":
                responses[0] = {"ok": False, "status": 500, "error": "test"}
            with self.subTest(bad=bad), patch.object(run_bench, "fetch_afd_stats", return_value=None), \
                    patch.object(run_bench, "run_single_prompt", side_effect=responses), \
                    patch.object(run_bench, "run_concurrency_level",
                                 return_value=dict(c8, succeeded=7 if bad == "c8" else 8)), \
                    patch.object(run_bench, "run_prefill_pair",
                                 return_value=dict(pf, cold_warm_exact=bad != "parity")):
                result = run_bench.run_suite(args)
                self.assertEqual(result["ok"], bad == "none")
                self.assertEqual(bool(result.get("errors")), bad != "none")

    def test_prefill_nonce_prevents_prefix_overlap_and_resolve_stats_urls(self) -> None:
        doc_cfg = json.loads((REPO_ROOT / "bench" / "prompts.json").read_text(encoding="utf-8"))["prefill"]
        d8 = run_bench.build_prefill_document(doc_cfg, 8192, nonce="run1-8k")
        d32 = run_bench.build_prefill_document(doc_cfg, 32768, nonce="run1-32k")
        self.assertFalse(d32.startswith(d8))
        self.assertIn("run1-8k", d8.splitlines()[0])
        self.assertEqual(
            run_bench.resolve_stats_urls("http://127.0.0.1:28130"),
            ["http://127.0.0.1:28131/afd_stats", "http://127.0.0.1:28130/afd_stats"],
        )
        self.assertEqual(
            run_bench.resolve_stats_urls("http://127.0.0.1:8090"),
            ["http://127.0.0.1:8091/afd_stats", "http://127.0.0.1:8090/afd_stats"],
        )
        self.assertEqual(
            run_bench.resolve_stats_urls("http://127.0.0.1:28130", "http://127.0.0.1:9999"),
            ["http://127.0.0.1:9999/afd_stats"],
        )

    def test_failed_requests_exit_nonzero_and_empty_stream_never_invents_tok_s(self) -> None:
        class _EdgeHandler(BaseHTTPRequestHandler):
            mode = "401"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "mock-edge"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.mode == "401":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"error":"unauthorized"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if self.mode == "reasoning":
                    for i in range(4):
                        ev = {"choices": [{"index": 0, "delta": {"reasoning": f"r{i} "}}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                # mode == "empty" emits only usage + [DONE]
                _end(self, 10, 4)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _EdgeHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            _EdgeHandler.mode = "401"
            rc = run_bench.main([
                "--url", f"http://127.0.0.1:{port}",
                "--quick", "--concurrency", "none", "--context", "none", "--no-warmup", "--json",
            ])
            self.assertEqual(rc, 1)

            _EdgeHandler.mode = "empty"
            empty_res = run_bench.stream_openai(f"http://127.0.0.1:{port}/v1/chat/completions", {"model": "m", "max_tokens": 32})
            self.assertFalse(empty_res["ok"])
            self.assertIsNone(empty_res["decode_tok_s"])

            _EdgeHandler.mode = "reasoning"
            r_res = run_bench.stream_openai(f"http://127.0.0.1:{port}/v1/chat/completions", {"model": "m", "max_tokens": 32})
            self.assertTrue(r_res["ok"])
            self.assertGreater(r_res["decode_tok_s"], 0.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_bench_gut_check_with_lock_or_predicted_and_quiet_skip(self) -> None:
        import tempfile

        pred_doc = {
            "schema": "hybridafd.predicted_benchmark.v1",
            "source": "predicted",
            "calibration_tier": "lock_digest",
            "decode_c1": {
                "base": {"tok_s": 50.0, "band_pct": 12.0},
                "speculative": {"tok_s": 100.0, "band_pct": 15.0},
            },
            "decode_batch": {"4": {"tok_s": 200.0, "band_pct": 18.0}},
            "prefill": [{"prompt_tokens": 8192, "cold_tok_s": 1000.0, "band_pct": 20.0, "warm_ttft_s": 0.1, "warm_band_pct": 30.0}],
            "node_memory_gib": {"gpu0": {"device_peak_gib": 25.0, "host_rss_gib": 6.0, "band_pct": 5.0}},
        }
        # 1. Passing run within symmetric band
        ok_bench = {
            "c1": {"pooled_tok_s": 96.0},
            "concurrency": [{"concurrency": 4, "succeeded": 4, "agg_tok_s": 195.0}],
            "prefill": [{"target_tokens": 8192, "prompt_tokens": 8192, "cold_ok": True, "cold_prefill_tok_s": 980.0, "warm_ok": True, "warm_ttft_s": 0.11}],
            "afd_stats": {"swap_used_mb": 0.0, "vram_peak_gib": 25.2, "host_rss_gib": 6.1},
        }
        gc_ok = run_bench.evaluate_bench_gut_check(ok_bench, pred_doc)
        self.assertTrue(gc_ok["ok"])
        self.assertEqual(gc_ok["status"], "OK")

        # 2. Degraded run outside 1.25x band with swap active ranks os_swap_active first
        bad_bench = {
            "c1": {"pooled_tok_s": 55.0},
            "concurrency": [{"concurrency": 4, "succeeded": 4, "agg_tok_s": 110.0}],
            "prefill": [],
            "afd_stats": {"swap_used_mb": 512.0},
        }
        gc_bad = run_bench.evaluate_bench_gut_check(bad_bench, pred_doc)
        self.assertFalse(gc_bad["ok"])
        self.assertEqual(gc_bad["status"], "WARN")
        self.assertEqual(gc_bad["ranked_culprits"][0]["code"], "os_swap_active")

        # 3. Loading from --lock wrapper works, and omitting both skips quietly
        with tempfile.TemporaryDirectory() as td:
            lk_path = Path(td) / "hybridafd.lock.json"
            lk_path.write_text(json.dumps({"schema": "hybridafd.placement_plan.v1", "predicted_benchmark": pred_doc}), encoding="utf-8")
            loaded = run_bench._load_predicted_benchmark(lock_path=str(lk_path))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["schema"], "fabrictune.predicted_benchmark.v1")
            self.assertIsNone(run_bench._load_predicted_benchmark())

    def test_real_afd_stats_nested_worker_info_bytes_and_lock_fail_fast(self) -> None:
        """P1-2 & P2-12: Normalize real coordinator /afd_stats payloads and fail fast on missing --lock."""
        pred_q4 = {
            "schema": "hybridafd.predicted_benchmark.v1",
            "source": "predicted",
            "calibration_tier": "lock_digest",
            "decode_c1": {
                "base": {"tok_s": 50.0, "band_pct": 12.0},
                "speculative": {"tok_s": 88.0, "band_pct": 15.0},
            },
            "decode_batch": {"4": {"tok_s": 140.0, "band_pct": 18.0}},
            "prefill": [],
            "node_memory_gib": {
                "gpu0": {"device_peak_gib": 28.0, "host_rss_gib": 4.0, "band_pct": 8.0},
                "mac0": {"device_peak_gib": 46.0, "band_pct": 8.0},
            },
        }
        # Exact Qwen4 /afd_stats schema (scalar *_bytes + nested worker_info + cuda_tuning_loaded)
        q4_stats = {
            "stats_schema": 1,
            "active": True,
            "family": "qwen4_moe",
            "quant": "bf16",
            "local_layers": 11,
            "remote_layers": 29,
            "gpu_vram_peak_bytes": int(28.2 * (1024 ** 3)),
            "host_rss_bytes": int(4.1 * (1024 ** 3)),
            "drafter_mode": "mtp1",
            "drafter_accept_rate": 0.78,
            "cuda_tuning_loaded": True,
            "cuda_gemv_bf16_nw": 8,
            "worker_info": {
                "mac_wired_gib": 45.8,
                "swap_used_mb": 0.0,
                "low_power_mode": False,
                "wired_limit_mb": 0,
                "tuning_sha256": "a" * 64,
            },
        }
        gc_q4 = run_bench.evaluate_bench_gut_check(
            {
                "c1": {"pooled_tok_s": 86.5},
                "concurrency": [{"concurrency": 4, "succeeded": 4, "agg_tok_s": 138.0}],
                "prefill": [],
                "afd_stats": q4_stats,
            },
            pred_q4,
        )
        self.assertTrue(gc_q4["ok"], f"Unexpected gut-check failure: {gc_q4}")
        metric_names = {c["metric"] for c in gc_q4.get("checks", [])}
        self.assertIn("node_memory_gib.gpu0.device_peak_gib", metric_names)
        self.assertIn("node_memory_gib.mac0.device_peak_gib", metric_names)

        # Nested swap_used_mb > 0 inside worker_info triggers os_swap_active culprit
        q4_swap = json.loads(json.dumps(q4_stats))
        q4_swap["worker_info"]["swap_used_mb"] = 1024.0
        gc_swap = run_bench.evaluate_bench_gut_check(
            {
                "c1": {"pooled_tok_s": 40.0},
                "concurrency": [{"concurrency": 4, "succeeded": 4, "agg_tok_s": 70.0}],
                "prefill": [],
                "afd_stats": q4_swap,
            },
            pred_q4,
        )
        self.assertFalse(gc_swap["ok"])
        self.assertEqual(gc_swap["ranked_culprits"][0]["code"], "os_swap_active")

        # Exact DS41 /afd_stats schema (list gpu_vram_peak_bytes: [r0, r1] + mac_phys_peak_bytes)
        norm_ds = run_bench._normalize_afd_stats(
            {
                "stats_schema": 1,
                "model": "deepseek-v41-flash",
                "gpu_vram_peak_bytes": [int(86.4 * (1024 ** 3)), int(86.1 * (1024 ** 3))],
                "host_rss_bytes": int(3.1 * (1024 ** 3)),
                "mac_phys_peak_bytes": int(138.2 * (1024 ** 3)),
                "drafter_mode": "dspark",
            }
        )
        self.assertEqual(norm_ds["vram_peak_gib_per_rank"], [86.4, 86.1])
        self.assertAlmostEqual(norm_ds["host_rss_gib"], 3.1, places=1)
        self.assertAlmostEqual(norm_ds["mac_wired_gib"], 138.2, places=1)

        # P2-12: Missing --lock fails immediately BEFORE contacting the server
        bad_args = run_bench.build_parser().parse_args(
            ["--url", "http://127.0.0.1:1", "--lock", "/tmp/definitely_missing_hybridafd_lock_99999.json", "--quick"]
        )
        with self.assertRaises(RuntimeError) as ctx:
            run_bench.run_suite(bad_args)
        self.assertIn("Prediction/lock file not found", str(ctx.exception))

    def test_concurrency_decode_window_excludes_ttft_and_matches_c1(self) -> None:
        import time

        class _DelayedTTFTHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                n_toks = min(int(req.get("max_tokens", 16)), 11)
                # Artificial 150ms TTFT/prefill delay followed by fast 5ms/token decode
                time.sleep(0.15)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i in range(n_toks):
                    if i > 0:
                        time.sleep(0.005)
                    ev = {"choices": [{"index": 0, "delta": {"content": f"w{i} "}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                _end(self, 32, n_toks)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _DelayedTTFTHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # Default stream_openai omits raw monotonic timestamps; include_timestamps=True includes them
            no_ts = run_bench.stream_openai(f"http://127.0.0.1:{port}/v1/chat/completions", {"model": "m", "max_tokens": 11})
            self.assertNotIn("t_first_token", no_ts)
            self.assertNotIn("t_end", no_ts)

            with_ts = run_bench.stream_openai(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {"model": "m", "max_tokens": 11},
                include_timestamps=True,
            )
            self.assertIn("t_first_token", with_ts)
            self.assertIn("t_end", with_ts)
            self.assertGreater(with_ts["t_end"], with_ts["t_first_token"])

            # C=1: primary agg_tok_s is end-to-end wall throughput (agg_method="wall"),
            # while agg_decode_span_tok_s matches pure decode-only per_user_tok_s.
            c1 = run_bench.run_concurrency_level(
                f"http://127.0.0.1:{port}", "m", ["prompt A"], 1, max_tokens=11
            )
            self.assertEqual(c1["agg_method"], "wall")
            self.assertEqual(c1["agg_tok_s"], c1["agg_wall_tok_s"])
            self.assertAlmostEqual(c1["agg_decode_span_tok_s"], c1["per_user_tok_s"], delta=2.0)
            self.assertGreater(c1["agg_decode_span_tok_s"], c1["agg_wall_tok_s"] * 2.0)

            # C=2 overlapped decode records wall agg_tok_s and secondary agg_decode_span_tok_s
            c2 = run_bench.run_concurrency_level(
                f"http://127.0.0.1:{port}", "m", ["prompt A", "prompt B"], 2, max_tokens=11
            )
            self.assertEqual(c2["succeeded"], 2)
            self.assertEqual(c2["agg_method"], "wall")
            self.assertEqual(c2["min_completion_tokens"], 11)
            self.assertEqual(c2["max_completion_tokens"], 11)
            self.assertEqual(c2["agg_tok_s"], c2["agg_wall_tok_s"])
            self.assertGreater(c2["agg_decode_span_tok_s"], c2["agg_wall_tok_s"] * 1.5)
            self.assertGreater(c2["agg_decode_span_tok_s"], c1["agg_decode_span_tok_s"] * 1.3)
        finally:
            srv.shutdown()
            srv.server_close()

        # Verify secondary steady_decode_tok_s telemetry is recorded separately from wall agg_tok_s
        class _AsymRateHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = (req.get("messages") or [{}])[0].get("content", "")
                n_toks = min(int(req.get("max_tokens", 21)), 21)
                dt = 0.005 if "FAST" in prompt else 0.015
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i in range(n_toks):
                    if i > 0:
                        time.sleep(dt)
                    ev = {"choices": [{"index": 0, "delta": {"content": f"w{i} "}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                _end(self, 16, n_toks)

        srv2 = ThreadingHTTPServer(("127.0.0.1", 0), _AsymRateHandler)
        port2 = srv2.server_address[1]
        t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        t2.start()
        try:
            c2_asym = run_bench.run_concurrency_level(
                f"http://127.0.0.1:{port2}", "m", ["FAST code prompt", "SLOW prose prompt"], 2, max_tokens=21
            )
            self.assertEqual(c2_asym["agg_method"], "wall")
            self.assertEqual(c2_asym["agg_tok_s"], c2_asym["agg_wall_tok_s"])
            self.assertIn("steady_decode_tok_s", c2_asym)
            self.assertGreater(c2_asym["steady_decode_tok_s"], c2_asym["agg_decode_span_tok_s"] * 1.4)
            self.assertEqual(c2_asym["peak_active_streams"], 2)
        finally:
            srv2.shutdown()
            srv2.server_close()

        # Verify concurrency_prompts no longer include the short early-EOS "17 times 23" prompt
        doc = json.loads((REPO_ROOT / "bench" / "prompts.json").read_text(encoding="utf-8"))
        for p in doc["concurrency_prompts"]:
            self.assertNotIn("17 times 23", p)
            self.assertGreaterEqual(len(p), 60)

    def test_standalone_window_uses_only_matching_native_counters(self) -> None:
        stub = {"active": False, "stats_schema": 1}
        before = dict(model="m", backend="metal", device="M5", prompt_tokens_total=90, cached_tokens_total=1,
                      generation_tokens_total=10, decode_rounds_total=7, preemptions_total=1,
                      requests_requeued=1, mtp_drafted_total=8, mtp_accepted_total=4, memory={"peak": 88})
        after = dict(before, prompt_tokens_total=100, generation_tokens_total=16, mtp_drafted_total=12,
                     mtp_accepted_total=7, decode_rounds_total=10, memory={"peak": 123})

        def poll(body, afd=stub):
            with patch.object(run_bench, "http_get_json", side_effect=[(200, afd), (200, body)]) as get:
                data = run_bench.standalone_stats("http://localhost:4321", "", "standalone_mac", "m")
                for call in get.call_args_list:
                    self.assertIn(call.args[0], ("http://localhost:4321/afd_stats", "http://localhost:4321/stats"))
                return data

        start, finish = poll(before), poll(after)
        window = run_bench.compute_afd_stats_delta(start, finish)
        self.assertTrue(window["delta_valid"])
        self.assertFalse(window["is_decode_delta"])
        self.assertEqual(window["generation_tokens_total"], 6)
        self.assertEqual(window["drafter_accept_rate"], 0.75)
        self.assertEqual(window["memory"], {"peak": 123})
        self.assertEqual(window["schedule_family"], "standalone")
        self.assertEqual(window["telemetry_source"], "/stats")
        self.assertNotIn("us_mac_gpu", window)
        for bad in (dict(before, device="M4"), dict(before, generation_tokens_total=8)):
            self.assertFalse(run_bench.compute_afd_stats_delta(start, poll(bad))["delta_valid"])
        for bad in (dict(before, backend="cuda"), dict(before, model="other")):
            with self.assertRaises(ValueError):
                poll(bad)
        for bad in (dict(before, mtp_accepted_total=9), dict(before, mtp_drafted_total=True), {"backend": "metal", "model": "m"}):
            self.assertIsNone(poll(bad))
        native = dict(active=True, execution_topology="standalone_mac", remote_layers=0, telemetry_version=2)
        self.assertEqual(poll(after, native)["telemetry_source"], "/afd_stats")
        self.assertEqual(poll(after, native)["generation_tokens_total"], 16)
        with self.assertRaises(ValueError):
            poll({}, native)
        self.assertFalse(run_bench.compute_afd_stats_delta(poll(after, native), poll(after, native))["delta_valid"])
        with self.assertRaises(ValueError):
            poll({}, dict(native, remote_layers=8))

    def test_native_telemetry_requires_fresh_same_server_decode(self) -> None:
        base = "http://127.0.0.1:28130"
        family = "qwen4"
        model = "Qwen4-35B-A3B-FP8"
        native = dict(telemetry_version=2, active=True, family="qwen4_moe", remote_layers=4,
                      schedule_family="two_lane_intra_layer", calls=4, rows=5)
        server = dict(backend="cuda", model=model, generation_tokens_total=3, decode_rounds_total=2)

        def poll(afd, stats=server):
            with patch.object(run_bench, "http_get_json", side_effect=[(200, afd), (200, stats)]) as get:
                data = run_bench.hybrid_stats(base, "", "", model, family)
                self.assertEqual([call.args[0] for call in get.call_args_list], [base + "/afd_stats", base + "/stats"])
                return data

        before = poll(native)
        after = poll(dict(native, calls=6, rows=7), dict(server, generation_tokens_total=5, decode_rounds_total=4))
        self.assertTrue(run_bench.compute_afd_stats_delta(before, after)["delta_valid"])
        for invalid in (before, dict(after, calls=4), dict(after, rows=5), dict(after, remote_layers=8),
                        dict(after, generation_tokens_total=3), dict(after, decode_rounds_total=2),
                        dict(after, server_model="foreign"), dict(after, family="other")):
            self.assertFalse(run_bench.compute_afd_stats_delta(before, invalid)["delta_valid"])
        partial = dict(before)
        partial.pop("rows")
        self.assertFalse(run_bench.compute_afd_stats_delta(partial, after)["delta_valid"])
        for bad in (dict(native, model="foreign"), dict(native, family="glm53_flash"), dict(native, family=None)):
            with self.assertRaises(ValueError):
                poll(bad)
        with self.assertRaises(ValueError):
            poll(native, dict(server, model="other"))

    def test_bad_server_identity_is_a_structured_failure(self) -> None:
        with patch.object(run_bench, "run_suite", side_effect=ValueError("wrong model")), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(run_bench.main(["--mode", "hybrid", "--json"]), 1)
            self.assertFalse(json.loads(output.getvalue())["ok"])

    def test_stats_redirect_is_not_followed(self) -> None:
        paths = []

        class Redirect(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                paths.append(self.path)
                if self.path == "/afd_stats":
                    self.send_response(302)
                    self.send_header("Location", "/different-owner")
                else:
                    self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"active":true}')

        with ThreadingHTTPServer(("127.0.0.1", 0), Redirect) as srv:
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}"
                self.assertIsNone(run_bench.fetch_afd_stats(url, stats_url=url, api_key="local"))
                self.assertEqual(paths, ["/afd_stats"])
            finally:
                srv.shutdown()
                thread.join()

    def test_explicit_sidecar_cannot_redirect_telemetry_to_another_host(self) -> None:
        with patch.object(run_bench, "http_get_json") as get:
            for url in ("http://gpu-b:28131", "https://gpu-a:28131", "http://gpu-a@gpu-b:28131",
                        "http://user@gpu-a:28131", "/afd_stats"):
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "benchmark host"):
                    run_bench.hybrid_stats("http://gpu-a:28130", "", url, "ckpt", "deepseek_v41")
                with self.subTest(mode="auto", url=url), self.assertRaisesRegex(ValueError, "benchmark host"):
                    run_bench.fetch_afd_stats("http://gpu-a:28130", stats_url=url, api_key="local")
            get.assert_not_called()
            get.return_value = (503, None)
            self.assertIsNone(run_bench.hybrid_stats("http://GPU-a:28130", "", "http://gpu-a:28131",
                                                     "ckpt", "deepseek_v41"))
            get.assert_called_once()

    def test_sidecar_is_bound_to_model_and_active_rpc_deltas(self) -> None:
        server = dict(backend="cuda", model="ckpt", generation_tokens_total=3, decode_rounds_total=2)
        abi = dict(model_type="deepseek_v41", model="deepseek-v41-flash", total_layers=40, local_layers=22,
                   schedule_family="staggered_2mb_cabi", telemetry_version=2, ok=1, window_calls=10, window_rows=14)

        def poll(afd):
            with patch.object(run_bench, "http_get_json", side_effect=[(200, afd), (200, server)]):
                return run_bench.hybrid_stats("http://localhost:28130", "", "", "ckpt", "deepseek_v41")

        snap = poll(abi)
        self.assertEqual(snap["server_model"], "ckpt")
        self.assertIsNone(poll(dict(abi, model_type="ergo")))
        self.assertFalse(run_bench.compute_afd_stats_delta(snap, snap)["delta_valid"])
        stale = dict(snap, generation_tokens_total=23, decode_rounds_total=21)
        self.assertFalse(run_bench.compute_afd_stats_delta(snap, stale)["delta_valid"])

    def test_compute_afd_stats_delta_tracks_cumulative_timers_buckets_and_prefill_guard(self) -> None:
        before = {
            "telemetry_version": 2,
            "schedule_family": "staggered_2mb_cabi",
            "local_layers": 22,
            "remote_layers": 18,
            "window_calls": 10,
            "window_rows": 40,
            "pingpong_calls": 10,
            "prefill_calls": 1,
            "us_l0_to_k": 100_000,
            "us_upper_total": 200_000,
            "us_coord_shared_expert": 25_000,
            "us_recv_blocked": 50_000,
            "window_row_buckets": {"b1": 1, "b2_3": 2, "b4_7": 7, "b8_15": 0, "b16p": 0},
            "worker_info": {"avg_queue_wait_us": 10.0, "avg_inflight_rpcs": 1.6, "rdma_rtt_us": 36.0},
        }
        after = {
            "telemetry_version": 2,
            "schedule_family": "staggered_2mb_cabi",
            "local_layers": 22,
            "remote_layers": 18,
            "window_calls": 30,
            "window_rows": 160,
            "pingpong_calls": 30,
            "prefill_calls": 1,
            "us_l0_to_k": 340_000,
            "us_upper_total": 620_000,
            "us_coord_shared_expert": 85_000,
            "us_recv_blocked": 170_000,
            "window_row_buckets": {"b1": 1, "b2_3": 2, "b4_7": 27, "b8_15": 0, "b16p": 0},
            "worker_info": {"avg_queue_wait_us": 12.5, "avg_inflight_rpcs": 1.8, "rdma_rtt_us": 36.5},
        }
        delta = run_bench.compute_afd_stats_delta(before, after, is_decode_delta=True)
        self.assertIsNotNone(delta)
        assert delta is not None
        self.assertTrue(delta["is_decode_delta"])
        self.assertEqual(delta["telemetry_version"], 2)
        self.assertEqual(delta["schedule_family"], "staggered_2mb_cabi")
        self.assertEqual(delta["window_calls"], 20)
        self.assertEqual(delta["window_rows"], 120)
        self.assertAlmostEqual(delta["avg_rows_per_window"], 6.0, places=4)
        self.assertEqual(delta["us_coord_shared_expert"], 60_000)
        self.assertEqual(delta["us_recv_blocked"], 120_000)
        self.assertEqual(delta["window_row_buckets"]["b4_7"], 20)
        self.assertEqual(delta["window_row_buckets"]["b1"], 0)
        self.assertEqual(delta["worker_info"]["avg_inflight_rpcs"], 1.8)

        # If prefill_calls advanced during window, is_decode_delta MUST be False (delta_valid stays True)
        after_pf = dict(after, prefill_calls=2)
        delta_pf = run_bench.compute_afd_stats_delta(before, after_pf, is_decode_delta=True)
        assert delta_pf is not None
        self.assertTrue(delta_pf["delta_valid"])
        self.assertFalse(delta_pf["is_decode_delta"])

        # Counter reset (after < before) or missing before MUST fail closed (delta_valid=False, is_decode_delta=False)
        after_reset = dict(after, window_calls=5)
        delta_reset = run_bench.compute_afd_stats_delta(before, after_reset, is_decode_delta=True)
        assert delta_reset is not None
        self.assertFalse(delta_reset["delta_valid"])
        self.assertFalse(delta_reset["is_decode_delta"])

        delta_nobefore = run_bench.compute_afd_stats_delta(None, after, is_decode_delta=True)
        assert delta_nobefore is not None
        self.assertFalse(delta_nobefore["delta_valid"])
        self.assertFalse(delta_nobefore["is_decode_delta"])

        # Real Zig .standard payload with nested `row_buckets` and weighted lifetime averages
        zig_before = {
            "telemetry_version": 2,
            "schedule_family": "two_lane_intra_layer",
            "local_layers": 12,
            "remote_layers": 33,
            "rpc_calls": 100,
            "decode_rpc_calls": 90,
            "prefill_rpc_calls": 10,
            "pingpong_calls": 40,
            "rpc_rows": 300,
            "tx_bytes": 100_000,
            "rx_bytes": 200_000,
            "fp8_wire_calls": 0,
            "draft_tokens_proposed": 50,
            "draft_tokens_accepted": 25,
            "drafter_accept_rate": 0.5000,
            "avg_decode_wire_rtt_us": 200.0,
            "avg_decode_recv_blocked_us": 150.0,
            "avg_decode_mac_gpu_us": 120.0,
            "avg_decode_mac_wall_us": 140.0,
            "row_buckets": {
                "b1": {"calls": 10, "net_us": 100.0, "mac_gpu_us": 80.0, "mac_wall_us": 90.0},
                "b2_4": {"calls": 80, "net_us": 200.0, "mac_gpu_us": 125.0, "mac_wall_us": 145.0},
                "b5_16": {"calls": 0, "net_us": 0.0, "mac_gpu_us": 0.0, "mac_wall_us": 0.0},
                "b17p": {"calls": 10, "net_us": 1000.0, "mac_gpu_us": 900.0, "mac_wall_us": 950.0},
            },
        }
        # Window adds 10 decode calls (b2_4) at net=300us, gpu=225us, wall=245us, rtt=300us, recv_blk=250us
        zig_after = {
            "telemetry_version": 2,
            "schedule_family": "two_lane_intra_layer",
            "local_layers": 12,
            "remote_layers": 33,
            "rpc_calls": 110,
            "decode_rpc_calls": 100,
            "prefill_rpc_calls": 10,
            "pingpong_calls": 50,
            "rpc_rows": 330,
            "tx_bytes": 140_000,
            "rx_bytes": 280_000,
            "fp8_wire_calls": 0,
            "draft_tokens_proposed": 70,
            "draft_tokens_accepted": 41,
            "drafter_accept_rate": 0.5857,
            "avg_decode_wire_rtt_us": 210.0,       # (90*200 + 10*300)/100
            "avg_decode_recv_blocked_us": 160.0,   # (90*150 + 10*250)/100
            "avg_decode_mac_gpu_us": 130.0,        # (90*120 + 10*220)/100
            "avg_decode_mac_wall_us": 150.0,       # (90*140 + 10*240)/100
            "row_buckets": {
                "b1": {"calls": 10, "net_us": 100.0, "mac_gpu_us": 80.0, "mac_wall_us": 90.0},
                "b2_4": {"calls": 90, "net_us": 211.1111, "mac_gpu_us": 136.1111, "mac_wall_us": 156.1111},
                "b5_16": {"calls": 0, "net_us": 0.0, "mac_gpu_us": 0.0, "mac_wall_us": 0.0},
                "b17p": {"calls": 10, "net_us": 1000.0, "mac_gpu_us": 900.0, "mac_wall_us": 950.0},
            },
        }
        z_delta = run_bench.compute_afd_stats_delta(zig_before, zig_after, is_decode_delta=True)
        assert z_delta is not None
        self.assertTrue(z_delta["delta_valid"])
        self.assertTrue(z_delta["is_decode_delta"])
        self.assertEqual(z_delta["rpc_rows"], 30)
        self.assertEqual(z_delta["tx_bytes"], 40_000)
        self.assertEqual(z_delta["rx_bytes"], 80_000)
        self.assertAlmostEqual(z_delta["avg_decode_wire_rtt_us"], 300.0, places=1)
        self.assertAlmostEqual(z_delta["avg_decode_recv_blocked_us"], 250.0, places=1)
        self.assertAlmostEqual(z_delta["avg_decode_mac_gpu_us"], 220.0, places=1)
        self.assertAlmostEqual(z_delta["avg_decode_mac_wall_us"], 240.0, places=1)
        self.assertAlmostEqual(z_delta["drafter_accept_rate"], 0.8, places=4)
        self.assertEqual(z_delta["row_buckets"]["b2_4"]["calls"], 10)
        self.assertAlmostEqual(z_delta["row_buckets"]["b2_4"]["net_us"], 300.0, places=1)
        self.assertAlmostEqual(z_delta["row_buckets"]["b2_4"]["mac_gpu_us"], 225.0, places=1)
        self.assertEqual(z_delta["row_buckets"]["b1"]["calls"], 0)
        self.assertEqual(z_delta["row_buckets"]["b17p"]["calls"], 0)

        # Zig .bucketed payload without prefill counter MUST NOT falsely set is_decode_delta=True
        q_before = {"calls": 10, "rows": 20, "avg_net_us": 100.0, "avg_mac_gpu_us": 80.0, "avg_mac_wall_us": 90.0, "dflash_avg_k": 5.5}
        q_after = {"calls": 20, "rows": 50, "avg_net_us": 150.0, "avg_mac_gpu_us": 120.0, "avg_mac_wall_us": 130.0, "dflash_avg_k": 5.8}
        q_delta = run_bench.compute_afd_stats_delta(q_before, q_after, is_decode_delta=True)
        assert q_delta is not None
        self.assertTrue(q_delta["delta_valid"])
        self.assertFalse(q_delta["is_decode_delta"])
        self.assertAlmostEqual(q_delta["avg_net_us"], 200.0, places=1)
        self.assertAlmostEqual(q_delta["avg_mac_gpu_us"], 160.0, places=1)
        self.assertIsNone(q_delta["dflash_avg_k"])

        # Ergo overlap_hidden_ratio denominator uses (us_upper_total + us_prefill_mac_rpc), C-ABI lifetime drafter averages nulled,
        # and derived us_overlap_saved decrease does not trigger false reset.
        ergo_b = {
            "family": "ergo",
            "window_calls": 10,
            "window_rows": 40,
            "prefill_calls": 1,
            "us_upper_total": 100_000,
            "us_prefill_mac_rpc": 20_000,
            "us_mac_wall": 200_000,
            "us_overlap_saved": 50_000,
            "overlap_hidden_ratio": 0.4,
            "drafter_accept_rate": 0.72,
            "dspark_avg_target_k": 6.0,
            "dspark_avg_accepted": 4.2,
        }
        ergo_a = {
            "family": "ergo",
            "window_calls": 20,
            "window_rows": 80,
            "prefill_calls": 1,
            "us_upper_total": 300_000,
            "us_prefill_mac_rpc": 20_000,
            "us_mac_wall": 400_000,
            "us_overlap_saved": 150_000,
            "overlap_hidden_ratio": 0.5,
            "drafter_accept_rate": 0.75,
            "dspark_avg_target_k": 6.1,
            "dspark_avg_accepted": 4.5,
        }
        e_delta = run_bench.compute_afd_stats_delta(ergo_b, ergo_a, is_decode_delta=True)
        assert e_delta is not None
        self.assertTrue(e_delta["delta_valid"])
        self.assertAlmostEqual(e_delta["overlap_hidden_ratio"], 0.5, places=4)
        self.assertIsNone(e_delta["drafter_accept_rate"])
        self.assertIsNone(e_delta["dspark_avg_target_k"])
        self.assertIsNone(e_delta["dspark_avg_accepted"])

        ergo_a_clamped = dict(ergo_a, us_overlap_saved=40_000)
        e_clamp = run_bench.compute_afd_stats_delta(ergo_b, ergo_a_clamped, is_decode_delta=True)
        assert e_clamp is not None
        self.assertTrue(e_clamp["delta_valid"])
        self.assertEqual(e_clamp["us_overlap_saved"], 0)

    def test_wait_server_idle_drains_background_jobs(self) -> None:
        from unittest import mock

        polls = iter([
            (200, {"running": 0, "waiting": 4}),
            (200, {"running": 1, "waiting": 2}),
            (200, {"running": 0, "waiting": 0}),
            (200, {"running": 0, "waiting": 0}),
        ])
        with mock.patch.object(run_bench, "http_get_json", side_effect=lambda *a, **k: next(polls)):
            ok = run_bench.wait_server_idle("http://127.0.0.1:28130", min_settle_s=0.0, timeout_s=1.0, poll_interval_s=0.0)
        self.assertTrue(ok)

        # Graceful fallback when /stats is absent or non-TensorFold
        with mock.patch.object(run_bench, "http_get_json", return_value=(404, None)):
            ok_missing = run_bench.wait_server_idle("http://127.0.0.1:28130", min_settle_s=0.0, timeout_s=1.0, poll_interval_s=0.0)
        self.assertTrue(ok_missing)

        # Returns False if server stays busy past timeout
        with mock.patch.object(run_bench, "http_get_json", return_value=(200, {"running": 1, "waiting": 0})):
            ok_timeout = run_bench.wait_server_idle("http://127.0.0.1:28130", min_settle_s=0.0, timeout_s=0.0, poll_interval_s=0.0)
        self.assertFalse(ok_timeout)

    def test_flush_prompt_cache_handles_supported_and_unsupported_servers(self) -> None:
        from unittest import mock

        with mock.patch.object(run_bench, "http_post_json", return_value=(200, {"object": "prompt_cache.flush", "states": 2})):
            self.assertTrue(run_bench.flush_prompt_cache("http://127.0.0.1:28130"))
        with mock.patch.object(run_bench, "http_post_json", return_value=(404, {"error": "not found"})):
            self.assertFalse(run_bench.flush_prompt_cache("http://127.0.0.1:28130"))
        with mock.patch.object(run_bench, "http_post_json", return_value=(501, {"error": "not supported"})):
            self.assertFalse(run_bench.flush_prompt_cache("http://127.0.0.1:28130"))

    def test_remote_quant_allowed_for_standalone_cuda_and_rejected_for_standalone_mac(self) -> None:
        fp = run_bench.resolve_bench_fingerprints(
            "qwen4-35b-bf16",
            quant="bf16",
            remote_quant="fp8",
            chips=["nvidia_rtx_pro_6000"],
            mode="standalone_cuda",
            model_family="qwen4",
            afd_stats={"active": False, "execution_topology": "standalone_cuda", "remote_layers": 0},
        )
        assert fp is not None
        self.assertEqual(fp["quant_family"], "bf16")
        self.assertEqual(fp["remote_quant_family"], "fp8")
        self.assertIn("kernel_fingerprint", fp)
        self.assertEqual(fp["mode"], "standalone_cuda")

        with self.assertRaisesRegex(ValueError, "hybrid or standalone_cuda"):
            run_bench.resolve_bench_fingerprints(
                "qwen4-35b-bf16",
                quant="bf16",
                remote_quant="fp8",
                chips=["apple_m5_ultra"],
                mode="standalone_mac",
                model_family="qwen4",
                afd_stats={"active": False, "execution_topology": "standalone_mac", "remote_layers": 0},
            )


if __name__ == "__main__":
    unittest.main()
