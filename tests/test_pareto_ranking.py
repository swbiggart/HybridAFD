#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Golden Pareto ranking & Pure BYO-Eval (Rule 8 Option A) contract tests."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from cli.afd_adapter import schema_bridge  # noqa: E402
from fabrictune.pareto import recommend_pareto  # noqa: E402
from fabrictune.schemas import MODEL_INTELLIGENCE_SCHEMA  # noqa: E402


def _synthetic_byo_registry() -> dict:
    """Pure synthetic BYO-eval fixture (zero opinionated third-party rankings bundled)."""
    return {
        "schema": MODEL_INTELLIGENCE_SCHEMA,
        "staleness_days": 180,
        "domains": {
            "composite": {"source_id": "synthetic_eval_v1", "scale_id": "0_to_100"},
            "coding": {"source_id": "synthetic_eval_v1", "scale_id": "0_to_100"},
        },
        "models": {
            "deepseek-ai/DeepSeek-V4.1-Flash-1017": {
                "status": "ranked",
                "source_id": "synthetic_eval_v1",
                "scale_id": "0_to_100",
                "reference_quant": "MXFP4",
                "scores": {"composite": 86.0, "coding": 88.0},
                "source_url": "https://example.invalid/evals/ds41",
                "benchmark_date_utc": "2026-11-01T00:00:00Z",
                "retrieved_at_utc": "2026-12-01T00:00:00Z",
                "license_note": "Synthetic unit-test fixture",
                "retention": {
                    "MXFP4": {"factor": 1.0, "retention_source": "cited_eval", "source_url": "https://example.invalid/evals/ds41", "benchmark_date_utc": "2026-11-01T00:00:00Z"},
                },
            },
            "nvidia/MiniMax-M3-NVFP4": {
                "status": "ranked",
                "source_id": "synthetic_eval_v1",
                "scale_id": "0_to_100",
                "reference_quant": "NVFP4",
                "scores": {"composite": 82.0, "coding": 80.0},
                "source_url": "https://example.invalid/evals/minimax",
                "benchmark_date_utc": "2026-11-01T00:00:00Z",
                "retrieved_at_utc": "2026-12-01T00:00:00Z",
                "license_note": "Synthetic unit-test fixture",
                "retention": {
                    "NVFP4": {"factor": 1.0, "retention_source": "cited_eval", "source_url": "https://example.invalid/evals/minimax", "benchmark_date_utc": "2026-11-01T00:00:00Z"},
                },
            },
            "Qwen/Qwen4-35B-A3B": {
                "status": "ranked",
                "source_id": "synthetic_eval_v1",
                "scale_id": "0_to_100",
                "reference_quant": "BF16",
                "scores": {"composite": 66.0, "coding": 64.0},
                "source_url": "https://example.invalid/evals/qwen4",
                "benchmark_date_utc": "2026-11-01T00:00:00Z",
                "retrieved_at_utc": "2026-12-01T00:00:00Z",
                "license_note": "Synthetic unit-test fixture",
                "retention": {
                    "BF16": {"factor": 1.0, "retention_source": "cited_eval", "source_url": "https://example.invalid/evals/qwen4", "benchmark_date_utc": "2026-11-01T00:00:00Z"},
                    "FP8": {"factor": 0.995, "retention_source": "heuristic_default"},
                },
            },
        },
    }


def _sample_candidates() -> list[dict]:
    return [
        {
            "repo_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "model_id": "deepseek-v41-flash",
            "quant": "MXFP4",
            "quality_tier": "tier_c",
            "active_c1_tok_s": 94.9,
            "active_c1_band_pct": 18.0,
            "max_context_tokens": 131072,
        },
        {
            "repo_id": "nvidia/MiniMax-M3-NVFP4",
            "model_id": "minimax-m3-nvfp4",
            "quant": "NVFP4",
            "quality_tier": "tier_c",
            "active_c1_tok_s": 27.9,
            "active_c1_band_pct": 12.0,
            "max_context_tokens": 131072,
        },
        {
            "repo_id": "Qwen/Qwen4-35B-A3B",
            "model_id": "qwen4-35b-bf16",
            "quant": "BF16",
            "quality_tier": "tier_a",
            "active_c1_tok_s": 100.3,
            "active_c1_band_pct": 18.0,
            "max_context_tokens": 1048576,
        },
        {
            "repo_id": "Qwen/Qwen4-35B-A3B",
            "model_id": "qwen4-35b-fp8",
            "quant": "FP8",
            "quality_tier": "tier_b",
            "active_c1_tok_s": 115.0,
            "active_c1_band_pct": 18.0,
            "max_context_tokens": 1048576,
        },
    ]


class TestParetoRanking(unittest.TestCase):
    def test_interactive_golden_ranking_and_pillar4_precedence(self) -> None:
        reg = _synthetic_byo_registry()
        cands = _sample_candidates()
        # 1. Under --workload-profile interactive (min_tok_s=20, v_sat=60):
        #    MiniMax (IQ=82, 27.9 tok/s) beats Qwen4-35B (IQ=66, 100.3 tok/s) when IQ lead >= 20%!
        mm_vs_q4 = [c for c in cands if c["model_id"] != "deepseek-v41-flash"]
        res = recommend_pareto(mm_vs_q4, goal="balanced_iq", workload_profile="interactive", registry=reg)
        self.assertTrue(res["ok"])
        self.assertEqual(res["winner"]["model_id"], "minimax-m3-nvfp4")
        # Pillar 4 Step 0 precedence: Qwen4-BF16 (100.3 >= 0.75 * 115.0) beat Qwen4-FP8 before cross-model ranking!
        ranked_ids = [c["model_id"] for c in res["ranked_candidates"]]
        self.assertIn("qwen4-35b-bf16", ranked_ids)
        self.assertNotIn("qwen4-35b-fp8", ranked_ids)

        # 2. Full portfolio under interactive pareto: DS41 + Qwen4-BF16 on frontier, DS41 wins balanced_iq
        res_all = recommend_pareto(cands, goal="pareto", workload_profile="interactive", registry=reg)
        self.assertTrue(res_all["ok"])
        self.assertEqual(res_all["picks"]["smartest_usable"]["model_id"], "deepseek-v41-flash")
        self.assertEqual(res_all["picks"]["sweet_spot"]["model_id"], "deepseek-v41-flash")
        self.assertEqual(res_all["picks"]["fastest_usable"]["model_id"], "qwen4-35b-bf16")

    def test_coding_profile_excludes_minimax_below_40_tok_s_floor(self) -> None:
        reg = _synthetic_byo_registry()
        cands = [c for c in _sample_candidates() if c["model_id"] in ("minimax-m3-nvfp4", "qwen4-35b-bf16")]
        res = recommend_pareto(cands, goal="balanced_iq", workload_profile="coding", registry=reg)
        self.assertTrue(res["ok"])
        # MiniMax at 27.9 tok/s (24.55 lower band) is excluded by coding's 40 tok/s floor
        ranked_ids = [c["model_id"] for c in res["ranked_candidates"]]
        self.assertEqual(ranked_ids, ["qwen4-35b-bf16"])

    def test_empty_usable_candidate_set_returns_err_no_feasible_candidate(self) -> None:
        reg = _synthetic_byo_registry()
        cands = [c for c in _sample_candidates() if c["model_id"] == "minimax-m3-nvfp4"]
        res = recommend_pareto(cands, goal="pareto", workload_profile="coding", registry=reg)
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "ERR_NO_FEASIBLE_CANDIDATE")
        self.assertEqual(len(res["near_misses"]), 1)
        self.assertTrue(any("min_tok_s" in v for v in res["near_misses"][0]["violated_constraints"]))

    def test_schema_bridge_accepts_hybridafd_model_intelligence_v1(self) -> None:
        reg = _synthetic_byo_registry()
        hyb = schema_bridge(reg, direction="to_hybridafd")
        self.assertEqual(hyb["schema"], "hybridafd.model_intelligence.v1")
        back = schema_bridge(hyb, direction="to_fabrictune")
        res = recommend_pareto(_sample_candidates(), goal="pareto", workload_profile="interactive", registry=back)
        self.assertTrue(res["ok"])

    def test_cli_plan_rule8_pure_byo_eval_and_physics_predictions(self) -> None:
        from cli.catalog import Catalog
        from cli.errors import HybridAFDError
        from cli.main import build_parser, main as cli_main
        from cli.plan_cmd import run_plan_cmd

        active_slugs = {m["slug"] for m in Catalog.load().public_models(include_lab=False)}

        # 1. Public --help advertises ONLY the 5 objective physics goals (no pareto/intelligence advertised)
        plan_help = build_parser()._subparsers._group_actions[0].choices["plan"].format_help()
        self.assertIn("{c1,prefill,batch,context,balanced}", plan_help)
        self.assertNotIn("--iq-domain", plan_help)

        # 2. --goal pareto WITHOUT --intelligence-file exits with code 2 (ERR_NON_INTERACTIVE_MISSING_ARG)
        with self.assertRaises(HybridAFDError) as ctx_err:
            run_plan_cmd(SimpleNamespace(vram=96, gpus=1, mac_ram=256, model="auto", goal="pareto"))
        self.assertEqual(ctx_err.exception.code, "ERR_NON_INTERACTIVE_MISSING_ARG")
        self.assertEqual(ctx_err.exception.exit_code, 2)

        rc_no_file = cli_main(["plan", "--vram", "96", "--mac-ram", "256", "--model", "auto", "--goal", "pareto", "--json"])
        self.assertEqual(rc_no_file, 2)

        # 3. BYO-eval flag (--iq-domain) WITHOUT --intelligence-file exits with code 2
        with self.assertRaises(HybridAFDError) as ctx_dom:
            run_plan_cmd(SimpleNamespace(vram=96, gpus=1, mac_ram=256, model="auto", goal="balanced", iq_domain="coding"))
        self.assertEqual(ctx_dom.exception.code, "ERR_NON_INTERACTIVE_MISSING_ARG")
        self.assertEqual(ctx_dom.exception.exit_code, 2)

        # 4. --goal pareto WITH explicit --intelligence-file succeeds
        with tempfile.TemporaryDirectory() as td:
            intel_path = Path(td) / "byo_eval.json"
            intel_path.write_text(
                json.dumps(schema_bridge(_synthetic_byo_registry(), direction="to_hybridafd"), indent=2),
                encoding="utf-8",
            )
            res_p = run_plan_cmd(
                SimpleNamespace(
                    vram=96,
                    gpus=1,
                    mac_ram=256,
                    model="auto",
                    goal="pareto",
                    intelligence_file=str(intel_path),
                    gpu_sku="nvidia_rtx_pro_6000_maxq",
                    mac_sku="apple_m5_ultra_80c",
                )
            )
            self.assertTrue(res_p["ok"])
            self.assertIn("pareto", res_p)
            self.assertEqual(res_p["selected"]["predicted_benchmark"]["schema"], "hybridafd.predicted_benchmark.v1")
            self.assertEqual(res_p["selected"]["predicted_benchmark"]["source"], "predicted")
            self.assertEqual(res_p["selected"]["predicted_benchmark"]["calibration_tier"], "sku_only")

        # 5. Physics goal + SKU flags emits predicted_benchmark (& quality_tiers when sibling quants exist)
        res_phys = run_plan_cmd(
            SimpleNamespace(
                vram=96,
                gpus=1,
                mac_ram=256,
                model="auto",
                goal="balanced",
                gpu_sku="nvidia_rtx_pro_6000_maxq",
                mac_sku="apple_m5_ultra_80c",
            )
        )
        self.assertTrue(res_phys["ok"])
        self.assertEqual(res_phys["selected"]["predicted_benchmark"]["source"], "predicted")
        if {"qwen4-35b-bf16", "qwen4-35b-fp8"} <= active_slugs:
            self.assertIn("quality_tiers", res_phys)
            self.assertTrue(any("Qwen4" in row["family"] for row in res_phys["quality_tiers"]))

        # 6. Impossible --min-tok-s floor on fitting models raises ERR_NO_FEASIBLE_CANDIDATE (exit 26)
        with self.assertRaises(HybridAFDError) as ctx_nf:
            run_plan_cmd(SimpleNamespace(vram=96, gpus=1, mac_ram=256, model="auto", goal="c1", min_tok_s=9999.0))
        self.assertEqual(ctx_nf.exception.code, "ERR_NO_FEASIBLE_CANDIDATE")
        self.assertEqual(ctx_nf.exception.exit_code, 26)
        self.assertGreater(len(ctx_nf.exception.details.get("near_misses") or []), 0)

    def test_cli_cluster_tune_lockfile_roundtrip_and_wifi_guard(self) -> None:
        from cli.catalog import Catalog
        from cli.errors import HybridAFDError
        from cli.serve_cmd import run_serve_cmd
        from cli.tune_cmd import run_tune_cmd
        from cli.worker_cmd import run_worker_cmd

        active_slugs = {m["slug"] for m in Catalog.load().public_models(include_lab=False)}
        test_slug = "qwen4-35b-bf16" if "qwen4-35b-bf16" in active_slugs else "deepseek-v41-flash"
        test_mac_ram = 96.0 if test_slug == "qwen4-35b-bf16" else 512.0

        class _MockTransport:
            def __init__(self, *, token: str = "", wifi: bool = False) -> None:
                self._wifi = wifi

            def fetch_worker_info_and_digest(self, host: str, port: int, **kwargs: object) -> dict:
                return {
                    "meta": {"cap_flags": 0x1C0, "probe_only": True},
                    "worker_info": {
                        "chip": "Apple M5 Ultra",
                        "gpu_cores": 80,
                        "ram_gib": test_mac_ram,
                        "wired_limit_mb": 0,
                        "swap_used_mb": 0.0,
                        "nic": {"iface": "en0", "media": "wifi" if self._wifi else "wired", "mtu": 1500, "is_wifi": self._wifi, "link_gbps": 10.0},
                    },
                    "tuning_digest": {"tuned": False},
                }

            def probe_link(self, host: str, port: int, **kwargs: object) -> dict:
                return {
                    "ok": True,
                    "probe_backend": "afd_wire_probe",
                    "rtt_min_us": 140.0,
                    "rtt_p50_us": 2400.0 if self._wifi else 180.0,
                    "rtt_p95_us": 4500.0 if self._wifi else 220.0,
                    "jitter_iqr_us": 800.0 if self._wifi else 12.0,
                    "bw_uplink_GB_s": 0.08 if self._wifi else 1.15,
                    "bw_downlink_GB_s": 0.08 if self._wifi else 1.15,
                    "bw_bidir_GB_s": 0.08 if self._wifi else 1.15,
                    "nic": {"iface": "eth0", "media": "wifi" if self._wifi else "wired", "mtu": 1500, "is_wifi": self._wifi, "link_gbps": 10.0},
                }

        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "hybridafd.lock.json"
            # 1. Wi-Fi misbind under --require-wired fails with ERR_SUBOPTIMAL_FABRIC (exit 25)
            with self.assertRaises(HybridAFDError) as ctx_wf:
                run_tune_cmd(
                    SimpleNamespace(
                        worker="198.51.100.5:29950",
                        token="tok123",
                        model=test_slug,
                        goal="balanced",
                        require_wired=True,
                        lock_out=str(lock_path),
                    ),
                    transport_factory=lambda **kw: _MockTransport(wifi=True, **kw),
                )
            self.assertEqual(ctx_wf.exception.code, "ERR_SUBOPTIMAL_FABRIC")
            self.assertEqual(ctx_wf.exception.exit_code, 25)

            # 2. Healthy 10GbE cluster tune writes hybridafd.placement_plan.v1 lockfile
            res = run_tune_cmd(
                SimpleNamespace(
                    worker="198.51.100.5:29950",
                    token="tok123",
                    model=test_slug,
                    goal="balanced",
                    require_wired=True,
                    lock_out=str(lock_path),
                ),
                transport_factory=lambda **kw: _MockTransport(wifi=False, **kw),
            )
            self.assertTrue(res["ok"])
            self.assertTrue(lock_path.is_file())
            lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(lock_doc["schema"], "hybridafd.placement_plan.v1")
            self.assertEqual(lock_doc["predicted_benchmark"]["schema"], "hybridafd.predicted_benchmark.v1")

            # 3. worker --lock and serve --lock consume lockfile cleanly in --dry-run
            w_res = run_worker_cmd(
                SimpleNamespace(lock=str(lock_path), weights=str(Path(td) / "mac-w"), dry_run=True),
                mac_probe_fn=lambda: {"os": "Linux", "ram_gib": test_mac_ram, "chip_slug": "apple_m5_ultra"},
                lan_ip_fn=lambda: "198.51.100.5",
            )
            self.assertTrue(w_res["ok"])
            self.assertEqual(w_res["model"], test_slug)
            self.assertEqual(w_res["local_layers"], lock_doc["adapter_config"]["local_layers"])

            s_res = run_serve_cmd(
                SimpleNamespace(
                    lock=str(lock_path),
                    weights=str(Path(td) / "gpu-w"),
                    skip_worker_probe=True,
                    dry_run=True,
                ),
                gpu_probe_fn=lambda: {"driver_ok": True, "gpus": 1, "total_vram_gib": 96.0, "arch": "sm_120", "names": ["RTX PRO 6000"]},
            )
            self.assertTrue(s_res["ok"])
            self.assertEqual(s_res["model"], test_slug)
            self.assertEqual(s_res["local_layers"], lock_doc["adapter_config"]["local_layers"])
            self.assertEqual(s_res["worker"], "198.51.100.5:29950")


if __name__ == "__main__":
    unittest.main()
