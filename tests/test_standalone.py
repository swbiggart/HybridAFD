# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v0.2.0 single-machine --standalone mode, opt-in --drafter, and CLI contracts."""
from __future__ import annotations

import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cli import main as cli_main
from cli.catalog import Catalog, CatalogValidationError, validate_catalog
from cli.download_cmd import run_download_cmd, validate_drafter_weights, validate_local_weights
from cli.errors import HybridAFDError
from cli.monitor_cmd import MonitorEngine, catalog_metal_worker_names
from cli.plan_cmd import format_plan_human, run_plan_cmd
from cli.serve_cmd import format_serve_human, run_serve_cmd


def _run_cli_json(argv: list[str]) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main.main(argv)
    return rc, json.loads(buf.getvalue())


class TestStandaloneCliEndToEnd(unittest.TestCase):
    """End-to-end tests invoking cli.main.main([...]) to verify argparse + dispatch."""

    def test_plan_standalone_mac_64g_fp8_selects_nvme(self) -> None:
        rc, payload = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "64",
            "--model", "qwen4-35b-fp8", "--context", "32768", "--slots", "4", "--json",
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(payload["mode"], "offline_plan")
        self.assertEqual(payload["execution_topology"], "standalone_mac")
        self.assertEqual(payload["selected"]["split"]["ple_offload"], "nvme")
        self.assertEqual(payload["selected"]["split"]["local_layers"], 40)
        self.assertEqual(payload["selected"]["split"]["remote_layers"], 0)
        self.assertEqual(payload["selected"]["memory_basis"], "estimated")
        human = format_plan_human(payload)
        self.assertIn("Standalone", human)
        self.assertIn("--role standalone", human)
        self.assertNotIn("mac_worker", human)

    def test_plan_standalone_mac_96g_fp8_selects_ram_at_32k_and_nvme_at_1m(self) -> None:
        rc, p32 = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "96",
            "--model", "qwen4-35b-fp8", "--context", "32768", "--slots", "4", "--json",
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(p32["selected"]["split"]["ple_offload"], "rtx_ram")

        rc2, p1m = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "96",
            "--model", "qwen4-35b-fp8", "--context", "1048576", "--slots", "2", "--json",
        ])
        # 2x 1M KV (~41 GiB) + 36.9 GiB active weights = 77.9 <= 78G cap -> fits with nvme PLE!
        self.assertEqual(rc2, 0)
        self.assertEqual(p1m["selected"]["split"]["ple_offload"], "nvme")

    def test_plan_standalone_mac_128g_bf16_selects_nvme(self) -> None:
        rc, payload = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "128",
            "--model", "qwen4-35b-bf16", "--context", "32768", "--slots", "4", "--json",
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(payload["selected"]["split"]["ple_offload"], "nvme")

    def test_plan_standalone_gpu_sm121_unified_cuda_and_32g_rejected(self) -> None:
        rc, p_spark = _run_cli_json([
            "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
            "--model", "qwen4-35b-fp8", "--context", "32768", "--slots", "4", "--json",
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(p_spark["execution_topology"], "standalone_gpu")
        self.assertEqual(p_spark["selected"]["hardware"]["memory_type"], "unified_cuda")
        self.assertEqual(p_spark["selected"]["split"]["ple_offload"], "rtx_ram")

        rc_5090, p_5090 = _run_cli_json([
            "plan", "--standalone", "gpu", "--vram", "32",
            "--model", "qwen4-35b-fp8", "--json",
        ])
        self.assertNotEqual(rc_5090, 0)
        self.assertEqual(p_5090["code"], "ERR_VRAM_CAP")

    def test_plan_standalone_unified_memory_accounts_for_host_rss_overhead(self) -> None:
        # 128 GiB DGX Spark (sm_121) 2x 1M: accounts for 11.0 GiB unified host RSS overhead
        # (rounded up from measured 10.97 GiB RSS at 4x36K -> 88.9 GiB nvme / 108.0 GiB rtx_ram).
        rc_nvme, p_nvme = _run_cli_json([
            "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
            "--model", "qwen4-35b-fp8", "--context", "1048576", "--slots", "2",
            "--ple-offload", "nvme", "--json",
        ])
        self.assertEqual(rc_nvme, 0)
        self.assertEqual(p_nvme["selected"]["split"]["host_rss_overhead_gib"], 11.0)
        self.assertAlmostEqual(p_nvme["selected"]["split"]["gpu_total_gib"], 88.9, places=1)

        rc_ram, p_ram = _run_cli_json([
            "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
            "--model", "qwen4-35b-fp8", "--context", "1048576", "--slots", "2",
            "--ple-offload", "ram", "--json",
        ])
        self.assertEqual(rc_ram, 0)
        self.assertEqual(p_ram["selected"]["split"]["host_rss_overhead_gib"], 11.0)
        self.assertAlmostEqual(p_ram["selected"]["split"]["gpu_total_gib"], 108.0, places=1)

        # Discrete CUDA GPU (sm_120) does NOT add unified host RSS into discrete VRAM total
        rc_disc, p_disc = _run_cli_json([
            "plan", "--standalone", "gpu", "--vram", "96", "--gpu-arch", "sm_120",
            "--model", "qwen4-35b-fp8", "--context", "32768", "--slots", "4", "--json",
        ])
        self.assertEqual(rc_disc, 0)
        self.assertEqual(p_disc["selected"]["split"]["host_rss_overhead_gib"], 0.0)
        self.assertAlmostEqual(p_disc["selected"]["split"]["gpu_total_gib"], 39.5, places=1)

        # macOS wired cap already carves out OS/host RAM: do NOT emit phantom Mac host_rss_overhead_gib
        rc_mac, p_mac = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "96",
            "--model", "qwen4-35b-fp8", "--context", "1048576", "--slots", "2", "--json",
        ])
        self.assertEqual(rc_mac, 0)
        self.assertNotIn("host_rss_overhead_gib", p_mac["selected"]["split"])
        self.assertAlmostEqual(p_mac["selected"]["split"]["mac_total_gib"], 77.9, places=1)

    def test_plan_standalone_rejects_incompatible_flags_and_enforces_min_ctx(self) -> None:
        # Reject --lock and --intelligence-file with ERR_INVALID_ARGS
        rc_lock, err_lock = _run_cli_json([
            "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
            "--lock", "/tmp/nonexistent-lock.json", "--json",
        ])
        self.assertNotEqual(rc_lock, 0)
        self.assertEqual(err_lock["code"], "ERR_INVALID_ARGS")

        rc_intel, err_intel = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "96",
            "--intelligence-file", "/tmp/nonexistent-intel.json", "--json",
        ])
        self.assertNotEqual(rc_intel, 0)
        self.assertEqual(err_intel["code"], "ERR_INVALID_ARGS")

        # Enforce --min-ctx against standalone context capacity (never silently return ok for 2M!)
        rc_ctx_auto, err_ctx_auto = _run_cli_json([
            "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
            "--min-ctx", "2000000", "--json",
        ])
        self.assertNotEqual(rc_ctx_auto, 0)
        self.assertEqual(err_ctx_auto["code"], "ERR_NO_FEASIBLE_CANDIDATE")

        rc_ctx_exp, err_ctx_exp = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "96", "--model", "qwen4-35b-fp8",
            "--min-ctx", "2000000", "--json",
        ])
        self.assertNotEqual(rc_ctx_exp, 0)
        self.assertEqual(err_ctx_exp["code"], "ERR_NO_FEASIBLE_CANDIDATE")

    def test_plan_standalone_auto_filters_supported_and_rejects_preset(self) -> None:
        rc, p_auto = _run_cli_json([
            "plan", "--standalone", "mac", "--mac-ram", "96", "--model", "auto", "--json",
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(p_auto["selected"]["model"], "qwen4-35b-fp8")
        expected_standalone = {
            m["slug"] for m in Catalog.load().public_models(include_lab=False)
            if bool(m.get("standalone_supported", False))
        }
        self.assertEqual({cand["model"] for cand in p_auto["candidates"]}, expected_standalone)
        self.assertIn("qwen4-35b-fp8", expected_standalone)
        self.assertIn("deepseek-v41-flash", expected_standalone)
        self.assertNotIn("glm-5.3-mxfp4", expected_standalone)

        rc_bad, err_bad = _run_cli_json([
            "plan", "--standalone", "gpu", "--preset", "1x-rtx5090-48g-qwen4-fp8", "--json",
        ])
        self.assertNotEqual(rc_bad, 0)
        self.assertEqual(err_bad["code"], "ERR_INVALID_ARGS")

    def test_plan_standalone_mac_nvfp4_models_when_in_catalog(self) -> None:
        cat_slugs = {m["slug"] for m in Catalog.load().models}
        if "minimax-m3-nvfp4" in cat_slugs:
            rc_ok, p_ok = _run_cli_json([
                "plan", "--standalone", "mac", "--mac-ram", "512",
                "--model", "minimax-m3-nvfp4", "--json",
            ])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(p_ok["execution_topology"], "standalone_mac")
            self.assertEqual(p_ok["selected"]["split"]["local_layers"], 60)
            self.assertEqual(p_ok["selected"]["split"]["remote_layers"], 0)
            rc_no, p_no = _run_cli_json([
                "plan", "--standalone", "mac", "--mac-ram", "256",
                "--model", "minimax-m3-nvfp4", "--json",
            ])
            self.assertNotEqual(rc_no, 0)
            self.assertEqual(p_no["code"], "ERR_MAC_MEMORY_CAP")
        if "nemotron-3-super-120b-nvfp4" in cat_slugs:
            rc_ok, p_ok = _run_cli_json([
                "plan", "--standalone", "mac", "--mac-ram", "128",
                "--model", "nemotron-3-super-120b-nvfp4", "--json",
            ])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(p_ok["execution_topology"], "standalone_mac")
            self.assertEqual(p_ok["selected"]["split"]["local_layers"], 88)
            self.assertEqual(p_ok["selected"]["split"]["remote_layers"], 0)
            rc_no, p_no = _run_cli_json([
                "plan", "--standalone", "mac", "--mac-ram", "96",
                "--model", "nemotron-3-super-120b-nvfp4", "--json",
            ])
            self.assertNotEqual(rc_no, 0)
            self.assertEqual(p_no["code"], "ERR_MAC_MEMORY_CAP")

    def test_download_role_standalone_and_drafter_cli(self) -> None:
        rc_s, p_s = _run_cli_json([
            "download", "--model", "qwen4-35b-fp8", "--role", "standalone",
            "--dir", "/tmp/test-q4-standalone", "--dry-run", "--json",
        ])
        self.assertEqual(rc_s, 0)
        self.assertEqual(p_s["role"], "standalone")
        self.assertEqual(p_s["plan"]["remote_layers"], 0)
        self.assertEqual(p_s["plan"]["resolution"], "standalone_full")

        rc_d, p_d = _run_cli_json([
            "download", "--model", "qwen4-35b-fp8", "--role", "drafter",
            "--dir", "/tmp/test-q4-dflash2", "--dry-run", "--json",
        ])
        self.assertEqual(rc_d, 0)
        self.assertEqual(p_d["role"], "drafter")
        self.assertIn("--revision", p_d["command"])
        self.assertIn("cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7", p_d["command"])
        self.assertEqual(p_d["plan"]["include"], ["config.json", "model.safetensors"])
        self.assertTrue(p_d["plan"]["third_party"])
        self.assertIn("third-party", p_d["third_party_notice"].lower())

    def test_serve_standalone_cli_ple_ram_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc, payload = _run_cli_json([
                "serve", "--standalone", "--model", "qwen4-35b-fp8",
                "--weights", str(Path(td) / "missing"),
                "--ple-offload", "ram", "--dry-run", "--json",
            ])
        # On macOS host with wired_limit_mb=0 it succeeds; if host wired_limit!=0 in CI, still proves argparse accepted --standalone & --ple-offload ram
        if rc == 0:
            self.assertEqual(payload["mode"], "dry_run")
            self.assertIn(payload["execution_topology"], ("standalone_mac", "standalone_gpu"))
            self.assertEqual(payload["env"]["AFD_PLE_OFFLOAD"], "rtx_ram")
        else:
            self.assertIn(payload["code"], ("ERR_WIRED_LIMIT", "ERR_MAC_MEMORY_CAP", "ERR_VRAM_CAP"))

    def test_monitor_standalone_flag_parses(self) -> None:
        parser = cli_main.build_parser()
        ns = parser.parse_args(["monitor", "--standalone", "--once", "--json"])
        self.assertTrue(ns.standalone)


class TestStandaloneServeSafetyAndPleResolver(unittest.TestCase):
    """Verify env scrubbing, conflict checks, platform dispatch, fail-closed wired limit, and PLE resolver."""

    def _make_full_weights(self, root: Path, *, filtered: bool = False, missing_shard: bool = False) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
        (root / "model-00001-of-00002.safetensors").write_bytes(b"0" * 16)
        if not missing_shard:
            (root / "model-00002-of-00002.safetensors").write_bytes(b"0" * 16)
        idx = {
            "metadata": {"hybridafd_filtered_shards": 1} if filtered else {},
            "weight_map": {
                "model.layers.0.weight": "model-00001-of-00002.safetensors",
                "model.layers.39.weight": "model-00002-of-00002.safetensors",
            },
        }
        (root / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
        return root

    def _make_drafter(self, root: Path) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text(json.dumps({"model_type": "dflash2"}), encoding="utf-8")
        (root / "model.safetensors").write_bytes(b"1" * 16)
        return root

    def _base_args(self, weights: Path, **overrides) -> SimpleNamespace:
        base = {
            "model": "qwen4-35b-fp8",
            "weights": str(weights),
            "standalone": True,
            "local_layers": None,
            "rank1_local_layers": None,
            "gpus": None,
            "tp_rank": None,
            "tp_master": None,
            "tp_port": 29955,
            "worker": None,
            "worker_peer1": None,
            "link_topology": "single_10gbe",
            "nic0_iface": None,
            "nic0_src_ip": None,
            "nic1_iface": None,
            "nic1_src_ip": None,
            "dspark_block": None,
            "dspark_policy": None,
            "dspark_min_k": None,
            "engram_offload": None,
            "ple_offload": None,
            "token": None,
            "host": "127.0.0.1",
            "port": 28130,
            "api_key": None,
            "unsafe_no_auth": False,
            "drafter": None,
            "context": 32768,
            "parallel": 4,
            "binary": None,
            "skip_worker_probe": False,
            "strict": False,
            "dry_run": False,
            "json": True,
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_env_scrubbing_and_inherited_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            fake_bin = Path(td) / "hybridafd-mac-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            fake_bin.chmod(0o755)
            captured_env: dict[str, str] = {}

            def fake_run(argv, env=None, check=False):
                captured_env.update(env or {})
                return SimpleNamespace(returncode=0)

            dirty = {
                "AFD_WORKER": "192.0.2.2:29950",
                "TF_AFD_REMOTE": "192.0.2.2:29950",
                "AFD_LOCAL_LAYER_MASK": "0x3",
                "TF_AFD_LOCAL_LAYERS": "10",
                "HYBRIDAFD_TOKEN": "secret-tok",
                "AFD_TOKEN": "secret-tok",
                "AFD_DRAFTER": "/tmp/sneaky-drafter",
                "TF_AFD_METAL_LIMIT_GIB": "48",
                "AFD_SIM_VRAM_GIB": "31.8",
            }
            with mock.patch.dict(os.environ, dirty, clear=False):
                res = run_serve_cmd(
                    self._base_args(w, binary=str(fake_bin)),
                    platform_fn=lambda: "Darwin",
                    mac_probe_fn=lambda: {"ram_gib": 96.0, "wired_limit_mb": 0},
                    run_fn=fake_run,
                )
            self.assertEqual(res["execution_topology"], "standalone_mac")
            for k in ("AFD_WORKER", "TF_AFD_REMOTE", "AFD_LOCAL_LAYER_MASK", "TF_AFD_LOCAL_LAYERS", "HYBRIDAFD_TOKEN", "AFD_TOKEN", "AFD_DRAFTER"):
                self.assertNotIn(k, captured_env)
                self.assertIn(k, res["env_unset"])
            self.assertEqual(res["inherited_overrides"]["TF_AFD_METAL_LIMIT_GIB"], "48")
            self.assertEqual(res["inherited_overrides"]["AFD_SIM_VRAM_GIB"], "31.8")

    def test_mac_ple_auto_resolver_all_tiers_and_drafter_charge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            d = self._make_drafter(Path(td) / "df")
            # 64 GB Mac FP8 -> nvme
            r64 = run_serve_cmd(
                self._base_args(w, dry_run=True),
                platform_fn=lambda: "Darwin",
                mac_probe_fn=lambda: {"ram_gib": 64.0, "wired_limit_mb": 0},
            )
            self.assertEqual(r64["env"]["AFD_PLE_OFFLOAD"], "nvme")

            # 96 GB Mac FP8 (4x32K) -> rtx_ram
            r96 = run_serve_cmd(
                self._base_args(w, dry_run=True, context=32768, parallel=4),
                platform_fn=lambda: "Darwin",
                mac_probe_fn=lambda: {"ram_gib": 96.0, "wired_limit_mb": 0},
            )
            self.assertEqual(r96["env"]["AFD_PLE_OFFLOAD"], "rtx_ram")

            # 96 GB Mac FP8 (2x1M) -> nvme
            r96_1m = run_serve_cmd(
                self._base_args(w, dry_run=True, context=1048576, parallel=2),
                platform_fn=lambda: "Darwin",
                mac_probe_fn=lambda: {"ram_gib": 96.0, "wired_limit_mb": 0},
            )
            self.assertEqual(r96_1m["env"]["AFD_PLE_OFFLOAD"], "nvme")

            # 128 GB Mac BF16 -> nvme
            r128 = run_serve_cmd(
                self._base_args(w, model="qwen4-35b-bf16", dry_run=True),
                platform_fn=lambda: "Darwin",
                mac_probe_fn=lambda: {"ram_gib": 128.0, "wired_limit_mb": 0},
            )
            self.assertEqual(r128["env"]["AFD_PLE_OFFLOAD"], "nvme")

            # Drafter VRAM charge scales with --parallel and is included in Darwin wired estimate
            r96_df = run_serve_cmd(
                self._base_args(w, dry_run=True, drafter=str(d), context=32768, parallel=4),
                platform_fn=lambda: "Darwin",
                mac_probe_fn=lambda: {"ram_gib": 96.0, "wired_limit_mb": 0},
            )
            self.assertEqual(r96_df["drafter"], str(d))
            self.assertNotIn("AFD_DRAFTER", r96_df["env_unset"])
            human = format_serve_human(r96_df)
            self.assertIn("Standalone", human)
            self.assertNotIn("Worker :", human)

    def test_mac_standalone_rejects_over_wired_cap_and_unknown_ram_and_sha_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            d = self._make_drafter(Path(td) / "df")
            # 64 GB Mac FP8 + explicit --ple-offload ram (58.6 > 50.0 wired cap) -> ERR_MAC_MEMORY_CAP
            with self.assertRaises(HybridAFDError) as ctx_ram:
                run_serve_cmd(
                    self._base_args(w, dry_run=True, ple_offload="ram", context=32768, parallel=4),
                    platform_fn=lambda: "Darwin",
                    mac_probe_fn=lambda: {"ram_gib": 64.0, "wired_limit_mb": 0},
                )
            self.assertEqual(ctx_ram.exception.code, "ERR_MAC_MEMORY_CAP")

            # 64 GB Mac FP8 + 4x1M KV (118.8 > 50.0 wired cap) -> ERR_MAC_MEMORY_CAP
            with self.assertRaises(HybridAFDError) as ctx_kv:
                run_serve_cmd(
                    self._base_args(w, dry_run=True, context=1048576, parallel=4),
                    platform_fn=lambda: "Darwin",
                    mac_probe_fn=lambda: {"ram_gib": 64.0, "wired_limit_mb": 0},
                )
            self.assertEqual(ctx_kv.exception.code, "ERR_MAC_MEMORY_CAP")

            # Unknown Mac RAM fails closed when dry_run=False
            fake_bin = Path(td) / "hybridafd-mac-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            fake_bin.chmod(0o755)
            with self.assertRaises(HybridAFDError) as ctx_unk:
                run_serve_cmd(
                    self._base_args(w, dry_run=False, binary=str(fake_bin)),
                    platform_fn=lambda: "Darwin",
                    mac_probe_fn=lambda: {"ram_gib": 0.0, "wired_limit_mb": 0},
                )
            self.assertEqual(ctx_unk.exception.code, "ERR_MAC_MEMORY_CAP")

            # Drafter SHA-256 mismatch raises ERR_WEIGHTS_MISMATCH
            cat_m = Catalog.load().get_model("qwen4-35b-fp8")
            with self.assertRaises(HybridAFDError) as ctx_sha:
                validate_drafter_weights(d, cat_m, drafter_entry=cat_m["optional_drafters"][0], verify_sha256=True)
            self.assertEqual(ctx_sha.exception.code, "ERR_WEIGHTS_MISMATCH")

    def test_sm121_standalone_unified_cuda_ple_resolver(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            spark_probe = lambda: {"driver_ok": True, "arch": "sm_121", "gpus": 1, "names": ["GB10"], "total_vram_gib": 128.0}
            r_fp8 = run_serve_cmd(
                self._base_args(w, dry_run=True, context=32768, parallel=4),
                platform_fn=lambda: "Linux",
                gpu_probe_fn=spark_probe,
            )
            self.assertEqual(r_fp8["execution_topology"], "standalone_gpu")
            self.assertEqual(r_fp8["env"]["AFD_LOCAL_LAYERS"], "40")
            self.assertEqual(r_fp8["env"]["AFD_PLE_OFFLOAD"], "rtx_ram")
            self.assertIn("hybridafd-server", r_fp8["command"][0])

            r_bf16_1m = run_serve_cmd(
                self._base_args(w, model="qwen4-35b-bf16", dry_run=True, context=1048576, parallel=2),
                platform_fn=lambda: "Linux",
                gpu_probe_fn=spark_probe,
            )
            self.assertEqual(r_bf16_1m["env"]["AFD_PLE_OFFLOAD"], "nvme")

    def test_plan_and_serve_standalone_single_source_of_truth_agreement(self) -> None:
        """P1-3 + P1-1: plan and serve agree identically across all 5 standalone memory/PLE cases."""
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            d = self._make_drafter(Path(td) / "df")
            spark_probe = lambda: {"driver_ok": True, "arch": "sm_121", "gpus": 1, "names": ["GB10"], "total_vram_gib": 128.0}
            rtx6000_probe = lambda: {"driver_ok": True, "arch": "sm_120", "gpus": 1, "names": ["RTX PRO 6000"], "total_vram_gib": 96.0}
            mac96_probe = lambda: {"ram_gib": 96.0, "wired_limit_mb": 0}

            # Case 1: 128 GiB Spark, FP8 3x1M --ple-offload ram -> BOTH plan and serve reject ERR_VRAM_CAP
            rc1, p1 = _run_cli_json([
                "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
                "--model", "qwen4-35b-fp8", "--context", "1048576", "--slots", "3",
                "--ple-offload", "ram", "--json",
            ])
            self.assertNotEqual(rc1, 0)
            self.assertEqual(p1["code"], "ERR_VRAM_CAP")
            with self.assertRaises(HybridAFDError) as s1:
                run_serve_cmd(
                    self._base_args(w, model="qwen4-35b-fp8", dry_run=True, context=1048576, parallel=3, ple_offload="ram"),
                    platform_fn=lambda: "Linux",
                    gpu_probe_fn=spark_probe,
                )
            self.assertEqual(s1.exception.code, "ERR_VRAM_CAP")

            # Case 2: 128 GiB Spark, BF16 4x32K --ple-offload auto -> BOTH plan and serve pick nvme
            rc2, p2 = _run_cli_json([
                "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
                "--model", "qwen4-35b-bf16", "--context", "32768", "--slots", "4",
                "--ple-offload", "auto", "--json",
            ])
            self.assertEqual(rc2, 0)
            s2 = run_serve_cmd(
                self._base_args(w, model="qwen4-35b-bf16", dry_run=True, context=32768, parallel=4, ple_offload="auto"),
                platform_fn=lambda: "Linux",
                gpu_probe_fn=spark_probe,
            )
            self.assertEqual(p2["selected"]["split"]["ple_offload"], "nvme")
            self.assertEqual(s2["env"]["AFD_PLE_OFFLOAD"], "nvme")

            # Case 3: 128 GiB Spark, FP8 2x1M --ple-offload ram -> BOTH plan and serve fit (108.0 <= 120.3 GiB)
            rc3, p3 = _run_cli_json([
                "plan", "--standalone", "gpu", "--vram", "128", "--gpu-arch", "sm_121",
                "--model", "qwen4-35b-fp8", "--context", "1048576", "--slots", "2",
                "--ple-offload", "ram", "--json",
            ])
            self.assertEqual(rc3, 0)
            s3 = run_serve_cmd(
                self._base_args(w, model="qwen4-35b-fp8", dry_run=True, context=1048576, parallel=2, ple_offload="ram"),
                platform_fn=lambda: "Linux",
                gpu_probe_fn=spark_probe,
            )
            self.assertEqual(p3["selected"]["split"]["ple_offload"], s3["env"]["AFD_PLE_OFFLOAD"])

            # Case 4: Discrete 96 GiB sm_120, FP8 4x32K -> BOTH plan and serve fit with auto PLE
            rc4, p4 = _run_cli_json([
                "plan", "--standalone", "gpu", "--vram", "96", "--gpu-arch", "sm_120",
                "--model", "qwen4-35b-fp8", "--context", "32768", "--slots", "4", "--json",
            ])
            self.assertEqual(rc4, 0)
            s4 = run_serve_cmd(
                self._base_args(w, model="qwen4-35b-fp8", dry_run=True, context=32768, parallel=4),
                platform_fn=lambda: "Linux",
                gpu_probe_fn=rtx6000_probe,
            )
            self.assertEqual(p4["selected"]["split"]["ple_offload"], s4["env"]["AFD_PLE_OFFLOAD"])

            # Case 5: 96 GB Mac, FP8 2x1M -> fits without drafter (77.9 <= 78.0), rejects with --drafter (78.4 > 78.0)
            rc5, p5 = _run_cli_json([
                "plan", "--standalone", "mac", "--mac-ram", "96",
                "--model", "qwen4-35b-fp8", "--context", "1048576", "--slots", "2", "--json",
            ])
            self.assertEqual(rc5, 0)
            s5 = run_serve_cmd(
                self._base_args(w, model="qwen4-35b-fp8", dry_run=True, context=1048576, parallel=2),
                platform_fn=lambda: "Darwin",
                mac_probe_fn=mac96_probe,
            )
            self.assertEqual(p5["selected"]["split"]["ple_offload"], s5["env"]["AFD_PLE_OFFLOAD"])
            with self.assertRaises(HybridAFDError) as s5_dr:
                run_serve_cmd(
                    self._base_args(w, model="qwen4-35b-fp8", dry_run=True, context=1048576, parallel=2, drafter=str(d)),
                    platform_fn=lambda: "Darwin",
                    mac_probe_fn=mac96_probe,
                )
            self.assertEqual(s5_dr.exception.code, "ERR_MAC_MEMORY_CAP")

    def test_standalone_no_drafts_wiring_and_drafter_conflict(self) -> None:
        """P1-6: --standalone --no-drafts propagates AFD_NO_MTP=1 / TF_AFD_NO_MTP=1 & rejects --drafter."""
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            d = self._make_drafter(Path(td) / "df")
            spark_probe = lambda: {"driver_ok": True, "arch": "sm_121", "gpus": 1, "names": ["GB10"], "total_vram_gib": 128.0}
            mac96_probe = lambda: {"ram_gib": 96.0, "wired_limit_mb": 0}

            for plat, kwargs in (
                ("Darwin", {"mac_probe_fn": mac96_probe}),
                ("Linux", {"gpu_probe_fn": spark_probe}),
            ):
                res = run_serve_cmd(
                    self._base_args(w, dry_run=True, no_drafts=True, no_thinking=True),
                    platform_fn=lambda p=plat: p,
                    **kwargs,
                )
                self.assertEqual(res["env"].get("AFD_NO_MTP"), "1")
                self.assertEqual(res["env"].get("TF_AFD_NO_MTP"), "1")
                self.assertIn("--no-drafts", res["command"])
                self.assertIn("--no-thinking", res["command"])
                self.assertIn("AFD_DRAFTER", res["env_unset"])

                with self.assertRaises(HybridAFDError) as conflict:
                    run_serve_cmd(
                        self._base_args(w, dry_run=True, no_drafts=True, drafter=str(d)),
                        platform_fn=lambda p=plat: p,
                        **kwargs,
                    )
                self.assertEqual(conflict.exception.code, "ERR_INVALID_ARGS")

    def test_mac_wired_limit_fails_closed_when_none_or_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            for bad_val in (None, 16384):
                with self.assertRaises(HybridAFDError) as ctx:
                    run_serve_cmd(
                        self._base_args(w, dry_run=True),
                        platform_fn=lambda: "Darwin",
                        mac_probe_fn=lambda bv=bad_val: {"ram_gib": 96.0, "wired_limit_mb": bv},
                    )
                self.assertEqual(ctx.exception.code, "ERR_WIRED_LIMIT")

    def test_standalone_rejects_filtered_and_incomplete_weights_and_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w_filt = self._make_full_weights(Path(td) / "filt", filtered=True)
            with self.assertRaises(HybridAFDError) as ctx1:
                validate_local_weights(w_filt, Catalog.load().get_model("qwen4-35b-fp8"), "standalone")
            self.assertEqual(ctx1.exception.code, "ERR_WEIGHTS_MISMATCH")

            w_miss = self._make_full_weights(Path(td) / "miss", missing_shard=True)
            with self.assertRaises(HybridAFDError) as ctx2:
                validate_local_weights(w_miss, Catalog.load().get_model("qwen4-35b-fp8"), "standalone")
            self.assertEqual(ctx2.exception.code, "ERR_WEIGHTS_MISMATCH")

            w_ok = self._make_full_weights(Path(td) / "ok")
            for bad_kw in (
                {"worker": "192.0.2.2:29950"},
                {"worker_peer1": "192.0.2.3:29950"},
                {"rank1_local_layers": 20},
                {"tp_rank": 0},
                {"gpus": 2},
                {"token": "tok"},
                {"engram_offload": "nvme"},
                {"dspark_block": 7},
                {"skip_worker_probe": True},
            ):
                with self.assertRaises(HybridAFDError) as ctx3:
                    run_serve_cmd(self._base_args(w_ok, dry_run=True, **bad_kw), platform_fn=lambda: "Linux")
                self.assertEqual(ctx3.exception.code, "ERR_INVALID_ARGS")

    def test_split_mode_zero_regression_on_presets_and_ple_auto(self) -> None:
        cat = Catalog.load()
        for preset_name, exp_k in (
            ("1x-rtx5090-48g-qwen4-fp8", 21),
            ("1x-rtx6000-512g-qwen4-bf16-2x1m", 32),
        ):
            res = run_plan_cmd(SimpleNamespace(preset=preset_name), catalog=cat)
            self.assertTrue(res["selected"]["fits"])
            self.assertEqual(res["selected"]["split"]["local_layers"], exp_k)
            self.assertEqual(res["selected"]["performance"]["source"], "measured")
            self.assertEqual(res["execution_topology"], "split")
            self.assertIsNone(cat.get_model(res["selected"]["model"]).get("drafter"))

        # Split serve on sm_121 keeps AFD_PLE_OFFLOAD=auto (zero split receipt change)
        with tempfile.TemporaryDirectory() as td:
            w = self._make_full_weights(Path(td) / "w")
            res = run_serve_cmd(
                self._base_args(
                    w, model="qwen4-35b-bf16", standalone=False, local_layers=6,
                    worker="192.0.2.2:29950", skip_worker_probe=True, dry_run=True,
                ),
                platform_fn=lambda: "Linux",
                gpu_probe_fn=lambda: {"driver_ok": True, "arch": "sm_121", "gpus": 1, "names": ["GB10"], "total_vram_gib": 128.0},
            )
            self.assertEqual(res["execution_topology"], "split")
            self.assertEqual(res["env"]["AFD_PLE_OFFLOAD"], "auto")
            self.assertIn("AFD_LOCAL_LAYER_MASK", res["env_unset"])
            self.assertIn("AFD_DRAFTER", res["env_unset"])


class TestMonitorAndCatalogValidation(unittest.TestCase):
    def test_monitor_positive_standalone_detection_and_mac_server_swap_guard(self) -> None:
        self.assertIn("hybridafd-mac-server", catalog_metal_worker_names())

        # Positive evidence: active=True, remote_layers=0 -> standalone_mac, mode stays "live"
        eng = MonitorEngine(model_slug="qwen4-35b-fp8", local_swap_mode="off")
        frame = eng.ingest(
            now_mono=100.0,
            stats={
                "stats_schema": 1,
                "active": True,
                "execution_topology": "standalone_mac",
                "active_drafter": "dflash2",
                "local_layers": 40,
                "remote_layers": 0,
            },
            stats_ok=True,
            health={"live": {"decode_tokens_per_second": 150.0}},
            api_ok=True,
            metrics=None,
            workers={},
            once_mode=True,
        )
        self.assertEqual(frame.mode, "live")
        self.assertEqual(frame.execution_topology, "standalone_mac")
        self.assertEqual(frame.drafter, "DFlash2")

        # Missing stats sidecar MUST stay split (never infer standalone from absence!)
        eng2 = MonitorEngine(model_slug="deepseek-v41-flash", local_swap_mode="off")
        frame2 = eng2.ingest(
            now_mono=100.0,
            stats=None,
            stats_ok=False,
            health={"live": {"decode_tokens_per_second": 80.0}},
            api_ok=True,
            metrics=None,
            workers={},
            once_mode=True,
        )
        self.assertEqual(frame2.mode, "live")
        self.assertEqual(frame2.execution_topology, "split")

    def test_catalog_validator_rejects_bad_standalone_and_optional_drafter_fields(self) -> None:
        raw = copy.deepcopy(Catalog.load().data)
        q4 = next(m for m in raw["models"] if m["slug"] == "qwen4-35b-fp8")

        bad1 = copy.deepcopy(raw)
        next(m for m in bad1["models"] if m["slug"] == "qwen4-35b-fp8")["standalone_supported"] = "yes"
        with self.assertRaises(CatalogValidationError):
            validate_catalog(bad1)

        bad2 = copy.deepcopy(raw)
        next(m for m in bad2["models"] if m["slug"] == "qwen4-35b-fp8")["standalone_gpu_min_gib"] = -1.0
        with self.assertRaises(CatalogValidationError):
            validate_catalog(bad2)

        bad3 = copy.deepcopy(raw)
        next(m for m in bad3["models"] if m["slug"] == "qwen4-35b-fp8")["optional_drafters"][0]["vram_gib"] = 0
        with self.assertRaises(CatalogValidationError):
            validate_catalog(bad3)
        self.assertTrue(q4["standalone_supported"])


if __name__ == "__main__":
    unittest.main()
