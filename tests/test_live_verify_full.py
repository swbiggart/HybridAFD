#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & loopback integration tests for Phase 2 opt-in `--live-verify-full`."""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli import serve_cmd, tune_cmd, worker_cmd  # noqa: E402
from cli.afd_adapter import (  # noqa: E402
    DRAFT_OFF_CLI_FLAGS,
    DRAFT_OFF_ENV,
    MIN_VERIFY_FULL_ROUNDS,
    AfdTopologyAdapter,
    build_abba_schedule,
    catalog_to_layer_graph,
    draft_off_controls_for_model,
    parse_verify_urls,
    probe_coordinator_step_us,
    run_live_verify_full,
)
from cli.catalog import Catalog  # noqa: E402
from cli.errors import HybridAFDError  # noqa: E402
from cli.main import build_parser, help_json_payload  # noqa: E402


class _FakeTransport:
    """Mock authenticated AFD fabric transport for deterministic cluster tune tests."""

    def __init__(self, *, token: str = "", timeout_s: float = 15.0) -> None:
        self.token = token
        self.timeout_s = timeout_s

    def fetch_worker_info_and_digest(
        self,
        host: str,
        port: int,
        *,
        quant: str = "",
        shape: str = "",
    ) -> dict[str, Any]:
        return {
            "worker_info": {
                "chip": "Apple M5 Ultra",
                "gpu_cores": 80,
                "ram_gib": 512.0,
                "wired_limit_mb": 0,
                "swap_used_mb": 0.0,
                "nic": {"iface": "en1", "media": "10Gbase-T", "link_gbps": 10.0, "mtu": 1500},
            },
            "tuning_digest": {
                "tuned": False,
                "dram_floor_GB_s": 990.0,
                "entries": [],
            },
        }

    def probe_link(self, host: str, port: int) -> dict[str, Any]:
        return {
            "ok": True,
            "rtt_min_us": 160.0,
            "rtt_p50_us": 185.0,
            "rtt_p95_us": 230.0,
            "jitter_iqr_us": 18.0,
            "bw_uplink_GB_s": 1.12,
            "bw_downlink_GB_s": 1.11,
            "bw_bidir_GB_s": 1.10,
            "nic": {"iface": "enp74s0", "media": "wired", "link_gbps": 10.0, "mtu": 1500, "is_wifi": False},
        }


def _find_adjacent_free_ports() -> tuple[int, int]:
    """Reserve an adjacent `(api_port, api_port + 1)` loopback port pair for HTTP + /afd_stats."""
    for _ in range(40):
        s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s1.bind(("127.0.0.1", 0))
        p1 = s1.getsockname()[1]
        s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s2.bind(("127.0.0.1", p1 + 1))
            s1.close()
            s2.close()
            return p1, p1 + 1
        except OSError:
            s1.close()
            s2.close()
    raise RuntimeError("Could not allocate adjacent loopback ports")


class _LoopbackCoordinator:
    """Minimal loopback OpenAI + `/afd_stats` HTTP server pair for live-verify-full tests."""

    def __init__(self, *, stats_payload: dict[str, Any], serve_stats: bool = True) -> None:
        self.stats_payload = dict(stats_payload)
        self.serve_stats = serve_stats
        self.chat_requests: list[dict[str, Any]] = []
        self.api_port, self.stats_port = _find_adjacent_free_ports()
        parent = self

        class ApiHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.chat_requests.append(body)
                resp = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "1 2 3 4"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": int(body.get("max_tokens", 16))},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class StatsHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                raw = json.dumps(parent.stats_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.api_srv = HTTPServer(("127.0.0.1", self.api_port), ApiHandler)
        self._t1 = threading.Thread(target=self.api_srv.serve_forever, daemon=True)
        self.stats_srv: HTTPServer | None = None
        self._t2: threading.Thread | None = None
        if serve_stats:
            self.stats_srv = HTTPServer(("127.0.0.1", self.stats_port), StatsHandler)
            self._t2 = threading.Thread(target=self.stats_srv.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    def __enter__(self) -> "_LoopbackCoordinator":
        self._t1.start()
        if self._t2 is not None:
            self._t2.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.api_srv.shutdown()
        self.api_srv.server_close()
        if self.stats_srv is not None:
            self.stats_srv.shutdown()
            self.stats_srv.server_close()


_MOCK_SILICON = (
    {
        "vendor": "nvidia",
        "sku_id": "nvidia_rtx_pro_6000_maxq",
        "ceilings": {"dram_floor_GB_s": 1640.0, "fp16_tflops": 438.0, "fp4_tflops": 1754.0},
    },
    {"status": "OK"},
    {"gpu_count": 1, "total_vram_gib": 96.0, "host_ram_usable_gib": 128.0},
)


def _make_cluster_and_graph() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    cat = Catalog.load()
    model = cat.get_model("deepseek-v41-flash")
    graph = catalog_to_layer_graph(model)
    cluster = {
        "nodes": [
            {
                "id": "gpu0",
                "role": "coordinator",
                "sku_id": "nvidia_rtx_pro_6000_maxq",
                "ceilings": {"dram_floor_GB_s": 1640.0, "fp16_tflops": 438.0, "fp4_tflops": 1754.0},
                "host": {"vram_or_ram_gib": 96.0, "host_ram_usable_gib": 128.0},
            },
            {
                "id": "mac0",
                "role": "worker",
                "sku_id": "apple_m5_ultra_80c",
                "ceilings": {"dram_floor_GB_s": 990.0, "fp16_tflops": 32.2},
                "host": {"vram_or_ram_gib": 512.0, "wired_limit_mb": 0, "swap_used_mb": 0.0},
            },
        ]
    }
    fabric = [
        {
            "src": "gpu0",
            "dst": "mac0",
            "link_class": "10gbe",
            "rtt_p50_us": 185.0,
            "bw_bidir_GB_s": 1.10,
            "mtu": 1500,
        }
    ]
    return cluster, fabric, graph, model


class TestLiveVerifyFull(unittest.TestCase):
    def test_01_cli_flags_and_help_json_registered(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "tune",
            "--worker", "127.0.0.1:29950",
            "--model", "deepseek-v41-flash",
            "--live-verify-full",
            "--weights", "./models/dsv41-hf",
            "--verify-k", "8,10,12",
            "--verify-rounds", "15",
            "--verify-steps", "16",
            "--dry-run",
            "--json",
        ])
        self.assertTrue(args.live_verify_full)
        self.assertEqual(args.weights, "./models/dsv41-hf")
        self.assertEqual(args.verify_k, "8,10,12")
        self.assertEqual(args.verify_rounds, 15)
        self.assertEqual(args.verify_steps, 16)
        self.assertTrue(args.dry_run)

        w_args = parser.parse_args([
            "worker",
            "--model", "deepseek-v41-flash",
            "--weights", "./models/dsv41-hf",
            "--direct-hf",
            "--dry-run",
        ])
        self.assertTrue(w_args.direct_hf)

        hj = help_json_payload()
        self.assertEqual(hj["schema"], "hybridafd.cli.v1")
        self.assertIn("tune", [s["name"] for s in hj["subcommands"]])

    def test_02_dry_run_plan_is_zero_write_and_draft_off(self) -> None:
        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / "hybridafd.lock.json"
            args = parser.parse_args([
                "tune",
                "--worker", "127.0.0.1:29950",
                "--model", "deepseek-v41-flash",
                "--live-verify-full",
                "--weights", "/tmp/direct_hf_ckpt",
                "--verify-k", "6,8,10",
                "--verify-rounds", "15",
                "--dry-run",
                "--lock-out", str(lock_p),
            ])
            with mock.patch.object(tune_cmd, "_probe_local_silicon_safe", return_value=_MOCK_SILICON):
                res = tune_cmd.run_tune_cmd(args, cwd=Path(td), transport_factory=_FakeTransport)

            self.assertTrue(res["ok"])
            self.assertTrue(res["dry_run"])
            self.assertIsNone(res["lock_file"])
            self.assertFalse(lock_p.exists(), "--dry-run must never write lockfile")

            lvf = res["live_verify_full"]
            self.assertEqual(lvf["draft"], "off")
            self.assertEqual(lvf["min_paired_wins"], 11)
            self.assertEqual(lvf["rounds"], 15)
            self.assertEqual(lvf["draft_off_cli_flags"], list(DRAFT_OFF_CLI_FLAGS))
            self.assertEqual(lvf["draft_off_env"], draft_off_controls_for_model("deepseek-v41-flash")["env"])
            self.assertEqual(len(lvf["abba_schedule"]), 15)
            self.assertEqual(lvf["abba_schedule"][0], list(reversed(lvf["abba_schedule"][1])))
            for k_str, cmd_info in lvf["commands_per_k"].items():
                self.assertTrue(cmd_info["direct_hf"])
                self.assertEqual(cmd_info["repack_gib"], 0.0)
                self.assertIn("--direct-hf", cmd_info["worker_cmd"])
                self.assertIn("--no-drafts", cmd_info["serve_cmd"])
                self.assertNotIn("--drafter", cmd_info["serve_cmd"])
                self.assertEqual(cmd_info["draft"], "off")

            txt = tune_cmd.format_tune_human(res)
            self.assertIn("DRY-RUN", txt)
            self.assertIn("draft=OFF", txt)

    def test_03_paired_win_gate_11_of_15_and_3_term_noise_floor(self) -> None:
        cluster, fabric, graph, model = _make_cluster_and_graph()
        adapter = AfdTopologyAdapter()
        incumbent_k = 8
        cand_ks = [6, 8, 10]

        # Case A: Challenger K=10 beats incumbent K=8 by 5% on 12/15 rounds -> MUST SWITCH
        def probe_switch(k: int, r: int, env: dict[str, str]) -> float:
            self.assertEqual(env["AFD_NO_MTP"], "1")
            self.assertEqual(env["TF_AFD_NO_MTP"], "1")
            self.assertNotIn("AFD_DSPARK_ENABLE", env)
            self.assertNotIn("AFD_MTP_ENABLE", env)
            if k == 8:
                return 10000.0
            if k == 10:
                return 9500.0 if r < 12 else 10050.0  # 12/15 wins, 500 us (>150 us hysteresis)
            return 10800.0

        res_a = run_live_verify_full(
            adapter=adapter,
            cluster=cluster,
            fabric=fabric,
            graph=graph,
            model_slug=model["slug"],
            incumbent_k=incumbent_k,
            worker_host="127.0.0.1",
            worker_port=29950,
            explicit_ks=cand_ks,
            rounds=15,
            step_probe_fn=probe_switch,
        )
        self.assertEqual(res_a["winner_k"], 10)
        self.assertTrue(res_a["switched"])
        self.assertEqual(res_a["tournament"]["stats"]["paired_wins"], 12)

        # Permutation invariance: reversed K order yields identical winner
        res_a_rev = run_live_verify_full(
            adapter=adapter,
            cluster=cluster,
            fabric=fabric,
            graph=graph,
            model_slug=model["slug"],
            incumbent_k=incumbent_k,
            worker_host="127.0.0.1",
            worker_port=29950,
            explicit_ks=list(reversed(cand_ks)),
            rounds=15,
            step_probe_fn=probe_switch,
        )
        self.assertEqual(res_a_rev["winner_k"], 10)

        # Case B: Challenger wins ONLY 10/15 rounds (< 11/15 gate) -> MUST KEEP INCUMBENT K=8
        def probe_10_of_15(k: int, r: int, _env: dict[str, str]) -> float:
            if k == 8:
                return 10000.0
            if k == 10:
                return 9400.0 if r < 10 else 10100.0  # 10/15 wins < 11 required!
            return 10900.0

        res_b = run_live_verify_full(
            adapter=adapter,
            cluster=cluster,
            fabric=fabric,
            graph=graph,
            model_slug=model["slug"],
            incumbent_k=incumbent_k,
            worker_host="127.0.0.1",
            worker_port=29950,
            explicit_ks=cand_ks,
            rounds=15,
            step_probe_fn=probe_10_of_15,
        )
        self.assertEqual(res_b["winner_k"], 8)
        self.assertFalse(res_b["switched"])
        self.assertEqual(res_b["tournament"]["stats"]["tie_break_reason"], "kept_default_within_hysteresis")

        # Case C: Challenger wins 15/15 by only 0.8% (< 1.5% relative hysteresis) -> MUST KEEP INCUMBENT
        def probe_within_hyst(k: int, _r: int, _env: dict[str, str]) -> float:
            return {6: 10500.0, 8: 10000.0, 10: 9920.0}[k]

        res_c = run_live_verify_full(
            adapter=adapter,
            cluster=cluster,
            fabric=fabric,
            graph=graph,
            model_slug=model["slug"],
            incumbent_k=incumbent_k,
            worker_host="127.0.0.1",
            worker_port=29950,
            explicit_ks=cand_ks,
            rounds=15,
            step_probe_fn=probe_within_hyst,
        )
        self.assertEqual(res_c["winner_k"], 8)
        self.assertFalse(res_c["switched"])

        # Case D: Challenger wins 12/15 with huge paired IQR -> 3rd noise-floor term blocks switch
        noisy_diffs = [200.0] * 4 + [210.0] * 4 + [900.0] * 4 + [-100.0] * 3  # med=210, IQR=700 -> 1.5*700=1050 > 210
        def probe_noisy_iqr(k: int, r: int, _env: dict[str, str]) -> float:
            if k == 8:
                return 10000.0
            if k == 10:
                return 10000.0 - noisy_diffs[r]
            return 11000.0

        res_d = run_live_verify_full(
            adapter=adapter,
            cluster=cluster,
            fabric=fabric,
            graph=graph,
            model_slug=model["slug"],
            incumbent_k=incumbent_k,
            worker_host="127.0.0.1",
            worker_port=29950,
            explicit_ks=cand_ks,
            rounds=15,
            step_probe_fn=probe_noisy_iqr,
        )
        self.assertEqual(res_d["winner_k"], 8)
        self.assertFalse(res_d["switched"])

    def test_04_cluster_tune_updates_lockfile_when_challenger_wins(self) -> None:
        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / "hybridafd.lock.json"
            args = parser.parse_args([
                "tune",
                "--worker", "127.0.0.1:29950",
                "--model", "deepseek-v41-flash",
                "--live-verify-full",
                "--verify-k", "6,8,10",
                "--verify-rounds", "15",
                "--lock-out", str(lock_p),
            ])

            def probe_prefers_k6(k: int, _r: int, _env: dict[str, str]) -> float:
                return {6: 8200.0, 8: 9800.0, 10: 10200.0}[k]

            with mock.patch.object(tune_cmd, "_probe_local_silicon_safe", return_value=_MOCK_SILICON):
                res = tune_cmd.run_tune_cmd(
                    args,
                    cwd=Path(td),
                    transport_factory=_FakeTransport,
                    step_probe_fn=probe_prefers_k6,
                )

            self.assertTrue(res["ok"])
            self.assertTrue(lock_p.is_file())
            lock_doc = json.loads(lock_p.read_text(encoding="utf-8"))
            self.assertEqual(lock_doc["schema"], "hybridafd.placement_plan.v1")
            self.assertEqual(lock_doc["adapter_config"]["local_layers"], 6)
            self.assertEqual(lock_doc["adapter_config"]["live_verify_full"]["winner_k"], 6)
            self.assertEqual(lock_doc["adapter_config"]["live_verify_full"]["draft"], "off")

    def test_05_loopback_http_probe_and_real_afd_stats_fail_closed_guards(self) -> None:
        # 1. Clean loopback server with REAL nested worker_info + drafter_mode="none" + local_layers=6
        with _LoopbackCoordinator(
            stats_payload={
                "stats_schema": 1,
                "local_layers": 6,
                "drafter_mode": "none",
                "worker_info": {"mac_wired_gib": 64.2, "swap_used_mb": 0.0, "wired_limit_mb": 0},
                "decode_step_us": 12345.5,
            }
        ) as srv:
            out = probe_coordinator_step_us(srv.base_url, expected_k=6, steps=8)
            self.assertEqual(out["step_us"], 12345.5)
            self.assertEqual(out["draft"], "off")
            self.assertEqual(out["local_layers"], 6)
            self.assertTrue(out["stats_checked"])
            self.assertEqual(len(srv.chat_requests), 1)
            self.assertEqual(srv.chat_requests[0]["temperature"], 0.0)
            self.assertEqual(srv.chat_requests[0]["max_tokens"], 8)

        # Fail-closed matrix against REAL coordinator /afd_stats shapes (must fail BEFORE chat request)
        fail_cases: list[tuple[str, dict[str, Any], bool, str]] = [
            ("nested_swap_512mb", {"local_layers": 6, "drafter_mode": "none", "worker_info": {"swap_used_mb": 512.0}}, True, "ERR_MAC_MEMORY_CAP"),
            ("nested_swap_null", {"local_layers": 6, "drafter_mode": "none", "worker_info": {"swap_used_mb": None}}, True, "ERR_LIVE_VERIFY_FAILED"),
            ("unreachable_stats", {}, False, "ERR_WORKER_UNREACHABLE"),
            ("active_mtp1", {"local_layers": 6, "drafter_mode": "mtp1", "worker_info": {"swap_used_mb": 0.0}}, True, "ERR_LIVE_VERIFY_FAILED"),
            ("null_drafter_mode", {"local_layers": 6, "drafter_mode": None, "worker_info": {"swap_used_mb": 0.0}}, True, "ERR_LIVE_VERIFY_FAILED"),
            ("missing_drafter_mode", {"local_layers": 6, "worker_info": {"swap_used_mb": 0.0}}, True, "ERR_LIVE_VERIFY_FAILED"),
            ("active_dspark", {"local_layers": 6, "drafter_mode": "dspark", "worker_info": {"swap_used_mb": 0.0}}, True, "ERR_LIVE_VERIFY_FAILED"),
            ("wrong_local_layers", {"local_layers": 20, "drafter_mode": "none", "worker_info": {"swap_used_mb": 0.0}}, True, "ERR_LIVE_VERIFY_FAILED"),
        ]
        for label, payload, serve_stats, want_code in fail_cases:
            with self.subTest(case=label), _LoopbackCoordinator(stats_payload=payload, serve_stats=serve_stats) as bad_srv:
                with self.assertRaises(HybridAFDError) as ctx_bad:
                    probe_coordinator_step_us(bad_srv.base_url, expected_k=6, steps=8)
                self.assertEqual(ctx_bad.exception.code, want_code, f"{label}: {ctx_bad.exception.message}")
                self.assertEqual(len(bad_srv.chat_requests), 0, f"{label}: must fail BEFORE chat request")

    def test_06_error_guards_and_zero_duplicate_tournament_code(self) -> None:
        parser = build_parser()
        # --live-verify-full without --worker -> ERR_NON_INTERACTIVE_MISSING_ARG
        args = parser.parse_args(["tune", "--live-verify-full"])
        with self.assertRaises(HybridAFDError) as ctx:
            tune_cmd.run_tune_cmd(args)
        self.assertEqual(ctx.exception.code, "ERR_NON_INTERACTIVE_MISSING_ARG")

        # Verify cli/afd_adapter.py delegates strictly to fabrictune.tournament (zero duplicate implementation)
        src = (REPO_ROOT / "cli" / "afd_adapter.py").read_text(encoding="utf-8")
        self.assertIn("from fabrictune.tournament import", src)
        self.assertNotIn("def select_deterministic_winner(", src)
        self.assertNotIn("def beats_significantly(", src)
        self.assertEqual(build_abba_schedule([6, 8, 10], 4), [[6, 8, 10], [10, 8, 6], [6, 8, 10], [10, 8, 6]])

    def test_07_loopback_multi_k_fail_closed_and_per_k_verify_url(self) -> None:
        parser = build_parser()
        silicon_mock = _MOCK_SILICON

        # (a) Single --verify-url reporting local_layers=20 for --verify-k 6,8,10 MUST fail closed & write NO lockfile
        with tempfile.TemporaryDirectory() as td, _LoopbackCoordinator(
            stats_payload={
                "local_layers": 20,
                "drafter_mode": "none",
                "worker_info": {"swap_used_mb": 0.0},
                "decode_step_us": 9500.0,
            }
        ) as wrong_srv:
            lock_p = Path(td) / "should_not_exist.lock.json"
            args_bad = parser.parse_args([
                "tune",
                "--worker", "127.0.0.1:29950",
                "--model", "deepseek-v41-flash",
                "--live-verify-full",
                "--verify-k", "6,8,10",
                "--verify-rounds", "5",
                "--verify-url", wrong_srv.base_url,
                "--lock-out", str(lock_p),
            ])
            with mock.patch.object(tune_cmd, "_probe_local_silicon_safe", return_value=silicon_mock):
                with self.assertRaises(HybridAFDError) as ctx_bad:
                    tune_cmd.run_tune_cmd(args_bad, cwd=Path(td), transport_factory=_FakeTransport)
            self.assertEqual(ctx_bad.exception.code, "ERR_LIVE_VERIFY_FAILED")
            self.assertIn("local_layers=20", ctx_bad.exception.message)
            self.assertFalse(lock_p.exists(), "Failed live-verify-full must NEVER write lockfile")
            self.assertEqual(len(wrong_srv.chat_requests), 0)

        # (b) Per-K --verify-url 6=...,8=... omitting solver incumbent K=10 MUST fail closed & write NO lockfile
        with tempfile.TemporaryDirectory() as td, _LoopbackCoordinator(
            stats_payload={
                "local_layers": 6,
                "drafter_mode": "none",
                "worker_info": {"swap_used_mb": 0.0},
                "decode_step_us": 8200.0,
            }
        ) as srv6, _LoopbackCoordinator(
            stats_payload={
                "local_layers": 8,
                "drafter_mode": "off",
                "worker_info": {"swap_used_mb": 0.0},
                "decode_step_us": 9900.0,
            }
        ) as srv8:
            lock_p = Path(td) / "missing_incumbent.lock.json"
            per_k_missing_inc = f"6={srv6.base_url},8={srv8.base_url}"
            single_u, mapped_u = parse_verify_urls(per_k_missing_inc)
            self.assertIsNone(single_u)
            self.assertEqual(mapped_u, {6: srv6.base_url, 8: srv8.base_url})

            # Also verify JSON dict parsing
            _, mapped_json = parse_verify_urls(json.dumps({"6": srv6.base_url, "8": srv8.base_url}))
            self.assertEqual(mapped_json, {6: srv6.base_url, 8: srv8.base_url})

            args_missing_inc = parser.parse_args([
                "tune",
                "--worker", "127.0.0.1:29950",
                "--model", "deepseek-v41-flash",
                "--live-verify-full",
                "--verify-k", "6,8",
                "--verify-rounds", "15",
                "--verify-url", per_k_missing_inc,
                "--lock-out", str(lock_p),
            ])
            with mock.patch.object(tune_cmd, "_probe_local_silicon_safe", return_value=silicon_mock):
                with self.assertRaises(HybridAFDError) as ctx_inc:
                    tune_cmd.run_tune_cmd(args_missing_inc, cwd=Path(td), transport_factory=_FakeTransport)
            self.assertEqual(ctx_inc.exception.code, "ERR_INVALID_ARGS")
            self.assertIn("incumbent K=10", ctx_inc.exception.message)
            self.assertFalse(lock_p.exists(), "Omitting solver incumbent K must NEVER write lockfile")
            self.assertEqual(len(srv6.chat_requests), 0)
            self.assertEqual(len(srv8.chat_requests), 0)

        # (c) Per-K --verify-url 10=...,8=... (including solver incumbent K=10):
        #     probes both K=10 and K=8, records incumbent_k=10, keeps K=10 inside noise floor,
        #     and switches to K=8 ONLY when K=8 wins the 11/15 + noise-floor tournament
        with tempfile.TemporaryDirectory() as td, _LoopbackCoordinator(
            stats_payload={
                "local_layers": 10,
                "drafter_mode": "none",
                "worker_info": {"swap_used_mb": 0.0},
                "decode_step_us": 10000.0,
            }
        ) as srv10, _LoopbackCoordinator(
            stats_payload={
                "local_layers": 8,
                "drafter_mode": "off",
                "worker_info": {"swap_used_mb": 0.0},
                "decode_step_us": 9920.0,  # 0.8% faster (< 1.5% hysteresis -> must keep incumbent K=10)
            }
        ) as srv8:
            per_k_spec = f"10={srv10.base_url},8={srv8.base_url}"
            lock_keep = Path(td) / "keep_incumbent.lock.json"
            args_keep = parser.parse_args([
                "tune",
                "--worker", "127.0.0.1:29950",
                "--model", "deepseek-v41-flash",
                "--live-verify-full",
                "--verify-k", "10,8",
                "--verify-rounds", "15",
                "--verify-url", per_k_spec,
                "--lock-out", str(lock_keep),
            ])
            with mock.patch.object(tune_cmd, "_probe_local_silicon_safe", return_value=silicon_mock):
                res_keep = tune_cmd.run_tune_cmd(args_keep, cwd=Path(td), transport_factory=_FakeTransport)
            self.assertTrue(res_keep["ok"])
            self.assertEqual(res_keep["live_verify_full"]["incumbent_k"], 10)
            self.assertEqual(res_keep["live_verify_full"]["winner_k"], 10)
            self.assertFalse(res_keep["live_verify_full"]["switched"])
            self.assertEqual(len(srv10.chat_requests), 15)
            self.assertEqual(len(srv8.chat_requests), 15)
            lock_keep_doc = json.loads(lock_keep.read_text(encoding="utf-8"))
            self.assertEqual(lock_keep_doc["adapter_config"]["local_layers"], 10)

            # Now K=8 decisively beats K=10 (8200 us vs 10000 us -> 15/15 wins >= 11/15 & > 1.5% noise floor)
            srv8.stats_payload["decode_step_us"] = 8200.0
            lock_switch = Path(td) / "switch_k8.lock.json"
            args_switch = parser.parse_args([
                "tune",
                "--worker", "127.0.0.1:29950",
                "--model", "deepseek-v41-flash",
                "--live-verify-full",
                "--verify-k", "10,8",
                "--verify-rounds", "15",
                "--verify-url", per_k_spec,
                "--lock-out", str(lock_switch),
            ])
            with mock.patch.object(tune_cmd, "_probe_local_silicon_safe", return_value=silicon_mock):
                res_switch = tune_cmd.run_tune_cmd(args_switch, cwd=Path(td), transport_factory=_FakeTransport)
            self.assertTrue(res_switch["ok"])
            self.assertEqual(res_switch["live_verify_full"]["incumbent_k"], 10)
            self.assertEqual(res_switch["live_verify_full"]["winner_k"], 8)
            self.assertTrue(res_switch["live_verify_full"]["switched"])
            self.assertEqual(res_switch["live_verify_full"]["min_paired_wins"], 11)
            self.assertEqual(len(srv10.chat_requests), 30)
            self.assertEqual(len(srv8.chat_requests), 30)
            self.assertTrue(lock_switch.is_file())
            lock_switch_doc = json.loads(lock_switch.read_text(encoding="utf-8"))
            self.assertEqual(lock_switch_doc["adapter_config"]["local_layers"], 8)

    def test_08_verify_rounds_floor_and_real_draft_off_controls_and_direct_hf_guard(self) -> None:
        cluster, fabric, graph, model = _make_cluster_and_graph()
        adapter = AfdTopologyAdapter()
        self.assertEqual(MIN_VERIFY_FULL_ROUNDS, 5)
        for bad_rounds in (0, 1, 4):
            with self.assertRaises(HybridAFDError) as ctx_r:
                run_live_verify_full(
                    adapter=adapter,
                    cluster=cluster,
                    fabric=fabric,
                    graph=graph,
                    model_slug=model["slug"],
                    incumbent_k=8,
                    worker_host="127.0.0.1",
                    worker_port=29950,
                    explicit_ks=[6, 8],
                    rounds=bad_rounds,
                    dry_run=True,
                )
            self.assertEqual(ctx_r.exception.code, "ERR_INVALID_ARGS")

        # Real per-family draft-disable controls (no inert env vars)
        self.assertIn("--no-drafts", draft_off_controls_for_model("deepseek-v41-flash")["cli_flags"])
        self.assertEqual(draft_off_controls_for_model("qwen4-35b-bf16")["env"].get("AFD_NO_MTP"), "1")
        self.assertEqual(draft_off_controls_for_model("nemotron-3-super-120b-nvfp4")["env"].get("TF_AFD_NO_MTP"), "1")
        for inert in ("AFD_DSPARK_ENABLE", "AFD_MTP_ENABLE", "AFD_DRAFT_DISABLE", "HYBRIDAFD_DRAFT_MODE"):
            self.assertNotIn(inert, DRAFT_OFF_ENV)

        # ./hybridafd serve --no-drafts forwards --no-drafts to native coordinator & rejects --drafter
        parser = build_parser()
        s_args = parser.parse_args([
            "serve",
            "--model", "deepseek-v41-flash",
            "--weights", "/tmp/nonexistent_dsv41",
            "--worker", "127.0.0.1:29950",
            "--no-drafts",
            "--skip-worker-probe",
            "--dry-run",
        ])
        s_res = serve_cmd.run_serve_cmd(s_args, gpu_probe_fn=lambda: {"driver_ok": False})
        self.assertIn("--no-drafts", s_res["command"])

        s_bad = parser.parse_args([
            "serve",
            "--model", "deepseek-v41-flash",
            "--weights", "/tmp/nonexistent_dsv41",
            "--worker", "127.0.0.1:29950",
            "--no-drafts",
            "--drafter", "/tmp/drafter",
            "--skip-worker-probe",
            "--dry-run",
        ])
        with self.assertRaises(HybridAFDError) as ctx_sd:
            serve_cmd.run_serve_cmd(s_bad, gpu_probe_fn=lambda: {"driver_ok": False})
        self.assertEqual(ctx_sd.exception.code, "ERR_INVALID_ARGS")

        # ./hybridafd worker --direct-hf rejects non-Big-4 quant families cleanly
        with self.assertRaises(HybridAFDError) as ctx_dhf:
            worker_cmd.build_worker_argv(
                {"slug": "custom-3bit-model", "quant_family": "custom_3bit", "metal_worker": "hybridafd-metal-custom"},
                binary=Path("/tmp/w"),
                weights_dir=Path("/tmp/m"),
                local_layers=4,
                bind_ip="127.0.0.1",
                port=29950,
                allow_peer=None,
                unsafe_no_auth=True,
                tuning_path=None,
                direct_hf=True,
            )
        self.assertEqual(ctx_dhf.exception.code, "ERR_INVALID_ARGS")

        if any(m.get("slug") == "qwen35-122b-q8" for m in Catalog.load().models):
            w_args_bad = parser.parse_args([
                "worker",
                "--model", "qwen35-122b-q8",
                "--weights", "/tmp/nonexistent_q8",
                "--direct-hf",
                "--dry-run",
            ])
            with self.assertRaises(HybridAFDError) as ctx_q8:
                worker_cmd.run_worker_cmd(w_args_bad, mac_probe_fn=lambda: {"os": "Linux"})
            self.assertEqual(ctx_q8.exception.code, "ERR_INVALID_ARGS")


if __name__ == "__main__":
    unittest.main()
