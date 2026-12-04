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


if __name__ == "__main__":
    unittest.main()
