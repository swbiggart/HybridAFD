#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for public benchmark runner (`bench/run_bench.py`) and `bench/prompts.json`."""
from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from bench import run_bench

REPO_ROOT = Path(__file__).resolve().parent.parent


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
                ev = {"choices": [{"text": tok}]}
            else:
                ev = {"choices": [{"delta": {"content": tok}}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.flush()
        usage_ev = {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": n_emit,
                "prompt_tokens_details": {"cached_tokens": cached},
            },
        }
        self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestPublicBenchRunner(unittest.TestCase):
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
            ])
            res = run_bench.run_suite(args)
            self.assertEqual(res["model"], "mock-hybridafd-model")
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
                        ev = {"choices": [{"delta": {"reasoning": f"r{i} "}}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                # mode == "empty" emits only usage + [DONE]
                usage_ev = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 20}}
                self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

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
            empty_res = run_bench.stream_openai(f"http://127.0.0.1:{port}/v1/chat/completions", {"model": "m"})
            self.assertFalse(empty_res["ok"])
            self.assertIsNone(empty_res["decode_tok_s"])

            _EdgeHandler.mode = "reasoning"
            r_res = run_bench.stream_openai(f"http://127.0.0.1:{port}/v1/chat/completions", {"model": "m"})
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
                    ev = {"choices": [{"delta": {"content": f"w{i} "}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                usage_ev = {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": n_toks}}
                self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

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
                    ev = {"choices": [{"delta": {"content": f"w{i} "}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                usage_ev = {"choices": [], "usage": {"prompt_tokens": 16, "completion_tokens": n_toks}}
                self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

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


if __name__ == "__main__":
    unittest.main()
