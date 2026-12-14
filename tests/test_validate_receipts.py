# SPDX-License-Identifier: Apache-2.0
"""Unit tests for public CI receipt validator (bench/validate_receipts.py)."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bench"))

import validate_receipts as vr  # noqa: E402

FIXED_NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


def _base_valid_receipt() -> dict:
    return {
        "schema": "hybridafd.benchmark.v1",
        "id": "synthetic-test-receipt-20261201",
        "timestamp_utc": "2026-12-01T00:00:00Z",
        "kernel_fingerprint": "0123456789abcdef",
        "anchor": True,
        "rig": {"id": "test-rig", "name": "Test Rig", "simulated": False},
        "topology": {
            "nodes": [
                {
                    "id": "gpu0",
                    "kind": "cuda",
                    "role": "coordinator",
                    "gpus": 1,
                    "simulated": {
                        "cap_gib": 31.8,
                        "per_gpu_cap_gib": 31.8,
                        "sim_host_bw_upper_bound_gbps": 1792.0,
                    },
                },
                {"id": "mac0", "kind": "metal", "role": "worker"},
            ]
        },
        "config": {"pingpong": True, "thinking_mode": "off"},
        "metrics": {
            "c1": {
                "pooled_tok_s": 85.0,
                "drafter_on_tok_s": 85.0,
                "drafter_off_tok_s": 60.0,
                "exact_vs_undrafted": True,
                "prompts": {"p1": {"exact_vs_undrafted": True}},
            },
            "breakdown": {
                "kind": "worker_rpc",
                "workers": [
                    {"node_id": "mac0", "avg_gpu_us": 180.0, "avg_wall_us": 195.0, "avg_rtt_us": 240.0},
                ],
                "step_anatomy": {
                    "c1_step_ms": 11.76,
                    "rtx_local_ms": 4.2,
                    "mac_rpc_ms": 7.4,
                    "mac_gpu_ms": 5.5,
                },
            },
            "concurrency": [
                {"concurrency": 2, "agg_tok_s": 120.0},
                {"concurrency": 8, "agg_tok_s": 155.0},
            ],
            "context": {
                "8k": {
                    "prompt_tokens": 11597,
                    "cold_ttft_s": 1.60,
                    "warm_ttft_s": 0.16,
                    "warm_cached_tokens": 11590,
                    "exact_cold_warm_parity": True,
                },
                "32k": {
                    "prompt_tokens": 46450,
                    "cold_ttft_s": 5.20,
                    "warm_ttft_s": 0.18,
                    "warm_cached_tokens": 46440,
                    "exact_cold_warm_parity": True,
                },
            },
            "memory": {
                "swap_mb": 0.0,
                "reserve_overflows": 0,
                "max_mid_pass_growth_bytes": 0,
                "nodes": [
                    {"node_id": "gpu0", "kind": "cuda", "used_gib": 22.1, "peak_gib": 22.1},
                    {"node_id": "mac0", "kind": "metal", "used_gib": 138.2, "peak_gib": 138.2},
                ],
            },
            "parity": {
                "status": "exact",
                "exact_c1_vs_undrafted": True,
                "copy_rewrite_matched": True,
                "matches_tp2_k20_reference": False,
            },
            "roofline": {
                "status": "pass",
                "dram_efficiency_pct": 85.0,
                "live_dram_efficiency_pct": 82.0,
                "empirical_floors": {
                    "chip_slug": "apple_m5_ultra",
                    "model_id": "acme/synthetic-moe",
                    "quant_family": "nvfp4",
                    "source": "hybridafd-tune-metal --mode bench-parity-cost",
                    "dvfs_droop_ratio": 1.02,
                    "wire_coalescing_ratio": 1.1,
                    "batch_points": [
                        {"batch": 1, "t_mem_copy_us": 150.0, "t_relaxed_us": 170.0, "t_exact_us": 176.0}
                    ],
                },
                "pathologies": {},
                "waivers": [],
            },
        },
    }


def _base_valid_standalone() -> dict:
    return {
        "schema": "hybridafd.standalone_baseline.v1",
        "id": "standalone_synthetic_m5ultra_qwen4_bf16",
        "timestamp_utc": "2026-12-01T00:00:00Z",
        "kernel_fingerprint": "847992f0ef0cc57e",
        "anchor": True,
        "quant_family": "bf16",
        "model": {
            "slug": "qwen4-35b-bf16",
            "name": "Qwen4-35B-A3B",
            "hf_repo": "Qwen/Qwen4-35B-A3B",
            "quant_family": "bf16",
        },
        "rig": {
            "label": "Standalone 512 GB Mac Studio M5 Ultra",
            "mode": "standalone_mac",
            "simulated": False,
            "nodes": [{"role": "standalone_mac", "chip": "Apple M5 Ultra", "ram_gb": 512}],
        },
        "engine": {
            "runner": "hybridafd serve --standalone",
            "speculative_decoding": "Official bundled MTP-1 + Opt-In DFlash2",
            "precision": "exact",
            "thinking_mode": "off",
            "context_len": 36864,
            "metal_tuning_table": "tuning/apple_m5_ultra_bf16.json",
        },
        "metrics": {
            "c1": {
                "pooled_tok_s": 85.45,
                "undrafted_pooled_tok_s": 50.81,
            },
            "opt_in_drafter": {
                "id": "dflash2",
                "c1": {
                    "pooled_tok_s": 105.26,
                    "undrafted_pooled_tok_s": 50.81,
                },
            },
            "breakdown": {
                "step_ms": 11.7,
                "step_anatomy": {
                    "c1_step_ms": 11.7,
                    "metal_local_ms": 11.5,
                },
            },
            "concurrency": [
                {"concurrency": 2, "agg_tok_s": 107.17},
                {"concurrency": 8, "agg_tok_s": 128.21},
            ],
            "context": {
                "8k": {
                    "prompt_tokens": 8288,
                    "cold_ttft_s": 8.66,
                    "warm_ttft_s": 0.13,
                    "warm_cached_tokens": 8283,
                    "cold_warm_exact": True,
                },
                "32k": {
                    "prompt_tokens": 32379,
                    "cold_ttft_s": 32.64,
                    "warm_ttft_s": 0.15,
                    "warm_cached_tokens": 32374,
                    "cold_warm_exact": True,
                },
            },
            "memory": {
                "mac_swap_used_mb": 0.0,
                "swap_delta_mb": 0.0,
                "system_swap_used_mb": 0.0,
                "nodes": [
                    {"node_id": "m5ultra", "kind": "metal", "used_gib": 119.15, "peak_gib": 119.15, "cap_gib": 440.0}
                ],
            },
            "parity": {
                "status": "exact",
                "mtp_on_vs_off_exact": "8/8",
                "dflash2_on_vs_off_exact": "8/8",
                "cold_warm_8k_exact": True,
                "cold_warm_32k_exact": True,
            },
            "roofline": {
                "status": "pass",
                "dram_efficiency_pct": 82.0,
                "waivers": [],
            },
        },
    }


class TestValidateReceipts(unittest.TestCase):
    def test_worker_quant_must_be_canonical_and_consistent(self):
        receipt = _base_valid_receipt()
        model = receipt["topology"]["model"] = dict(quant_family="bf16", remote_quant_family="fp8")
        self.assertTrue(vr.validate_receipt_data(receipt, now_utc=FIXED_NOW)["ok"])
        for invalid in (None, 123, "fp8-b128", "fp8junk", "unknown"):
            model["remote_quant_family"] = invalid
            result = vr.validate_receipt_data(receipt, now_utc=FIXED_NOW)
            self.assertTrue(any("remote_quant_family" in err for err in result["hard_fails"]))
        model["remote_quant_family"] = "fp8"
        receipt["provenance"] = {"remote_quant_family": "bf16"}
        self.assertFalse(vr.validate_receipt_data(receipt, now_utc=FIXED_NOW)["ok"])


    def test_valid_synthetic_receipt_passes(self) -> None:
        res = vr.validate_receipt_data(_base_valid_receipt(), name="ok.json")
        self.assertTrue(res["ok"], res["hard_fails"])
        self.assertEqual(res["hard_fails"], [])

    def test_rejects_nan_inf_and_negative_values(self) -> None:
        # P1-1: literal NaN in JSON file rejected by CLI parser
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "nan.json"
            raw = json.dumps(_base_valid_receipt()).replace('"swap_mb": 0.0', '"swap_mb": NaN')
            fp.write_text(raw, encoding="utf-8")
            self.assertEqual(vr.main([str(fp)]), 1)

        # In-memory NaN / negative values fail closed
        for field, val in (("swap_mb", float("nan")), ("swap_mb", -5.0), ("swap_mb", "nan"), ("reserve_overflows", float("nan"))):
            r = _base_valid_receipt()
            r["metrics"]["memory"][field] = val
            res = vr.validate_receipt_data(r)
            self.assertFalse(res["ok"], f"expected fail for {field}={val!r}")

        r_c1 = _base_valid_receipt()
        r_c1["metrics"]["c1"]["pooled_tok_s"] = float("nan")
        self.assertFalse(vr.validate_receipt_data(r_c1)["ok"])

    def test_rejects_simulated_cap_bypasses(self) -> None:
        # P1-2a: peak_gib lower than used_gib must not hide spill
        r_used = _base_valid_receipt()
        r_used["metrics"]["memory"]["nodes"][0]["peak_gib"] = 20.0
        r_used["metrics"]["memory"]["nodes"][0]["used_gib"] = 40.0
        res = vr.validate_receipt_data(r_used)
        self.assertFalse(res["ok"])
        self.assertTrue(any("simulated_cap_gib" in f for f in res["hard_fails"]))

        # P1-2b: rig.simulated.cap_gib enforced even when node.simulated is absent
        r_rig = _base_valid_receipt()
        del r_rig["topology"]["nodes"][0]["simulated"]
        r_rig["rig"]["simulated"] = {"target": "RTX 5090", "cap_gib": 31.8}
        r_rig["metrics"]["memory"]["nodes"][0]["peak_gib"] = 40.0
        res = vr.validate_receipt_data(r_rig)
        self.assertFalse(res["ok"])
        self.assertTrue(any("simulated_cap_gib" in f for f in res["hard_fails"]))

        # P1-2c: multi-GPU derived per_gpu_cap (cap / gpus) catches asymmetric spill
        r_2gpu = _base_valid_receipt()
        r_2gpu["topology"]["nodes"][0]["gpus"] = 2
        r_2gpu["topology"]["nodes"][0]["simulated"] = {"cap_gib": 63.6}
        r_2gpu["metrics"]["memory"]["nodes"][0]["peak_gib"] = 60.0
        r_2gpu["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = [40.0, 20.0]
        res = vr.validate_receipt_data(r_2gpu)
        self.assertFalse(res["ok"])
        self.assertTrue(any("per_gpu_cap" in f for f in res["hard_fails"]))

        # P1-2d: missing measurement or non-numeric cap_gib fails closed
        r_nom = _base_valid_receipt()
        del r_nom["metrics"]["memory"]["nodes"][0]["peak_gib"]
        del r_nom["metrics"]["memory"]["nodes"][0]["used_gib"]
        self.assertFalse(vr.validate_receipt_data(r_nom)["ok"])

        # P2: per_gpu_peak_gib with missing/1 gpus still derives per-GPU cap, and inflated per_gpu_cap_gib fails
        r_nogpus = _base_valid_receipt()
        del r_nogpus["topology"]["nodes"][0]["gpus"]
        r_nogpus["topology"]["nodes"][0]["simulated"] = {"cap_gib": 63.6}
        r_nogpus["metrics"]["memory"]["nodes"][0]["peak_gib"] = 60.0
        r_nogpus["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = [40.0, 20.0]
        self.assertFalse(vr.validate_receipt_data(r_nogpus)["ok"])

        r_inflated = _base_valid_receipt()
        r_inflated["topology"]["nodes"][0]["gpus"] = 2
        r_inflated["topology"]["nodes"][0]["simulated"] = {"cap_gib": 63.6, "per_gpu_cap_gib": 63.6}
        r_inflated["metrics"]["memory"]["nodes"][0]["peak_gib"] = 60.0
        r_inflated["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = [40.0, 20.0]
        self.assertFalse(vr.validate_receipt_data(r_inflated)["ok"])

    def test_rejects_nested_and_nonbool_parity_failures(self) -> None:
        # P1-3: deny-by-default recursive parity scan catches all shipped & nested parity keys
        cases = [
            lambda r: r["metrics"]["context"]["8k"].__setitem__("exact_cold_warm_parity", False),
            lambda r: r["metrics"]["c1"]["prompts"]["p1"].__setitem__("exact_vs_undrafted", False),
            lambda r: r["metrics"]["parity"].__setitem__("copy_rewrite_matched", False),
            lambda r: r["metrics"]["parity"].__setitem__("exact_c1_vs_undrafted", False),
            lambda r: r["metrics"]["parity"].__setitem__("own_k_cold_warm_exact", False),
            lambda r: r["metrics"]["parity"].__setitem__("all_exact", False),
            lambda r: r["metrics"]["parity"].__setitem__("exact_copy_rewrite_vs_undrafted", False),
            lambda r: r["metrics"]["parity"].__setitem__("own_k_partial_lcp_exact", False),
            lambda r: r["metrics"]["parity"].__setitem__("own_k_prefix_checks", {"cold_warm_exact": False, "partial_lcp_exact": True}),
            lambda r: r["metrics"]["parity"].__setitem__("own_k_prefix_checks", {"cold_warm_exact": True, "partial_lcp_exact": False}),
            lambda r: r["metrics"]["parity"].__setitem__("matched", "6/7"),
            lambda r: r["metrics"]["parity"].__setitem__("vram_cap_enforced", False),
            lambda r: r["metrics"]["c1"].__setitem__("rewrite", {"exact_vs_b1": False}),
            lambda r: r["metrics"]["c1"].__setitem__("workloads", {"code": {"exact_vs_undrafted": False}}),
            lambda r: r["metrics"]["parity"].__setitem__("exact_vs_undrafted", "false"),
            lambda r: r["metrics"]["parity"].__setitem__("exact_vs_undrafted", 0),
            lambda r: (
                r["metrics"]["c1"]["prompts"]["p1"].__setitem__("sha256", "aaaaaaaaaaaaaaaa"),
                r["metrics"]["parity"].__setitem__("undrafted_shas", {"p1": "bbbbbbbbbbbbbbbb"}),
            ),
            lambda r: (
                r["metrics"]["c1"].__setitem__("copy_rewrite_sha256_16", "aaaaaaaaaaaaaaaa"),
                r["metrics"]["parity"].__setitem__("undrafted_shas", {"copy_rewrite": "bbbbbbbbbbbbbbbb"}),
            ),
            lambda r: (
                r["metrics"]["c1"].__setitem__("copy_rewrite_sha256_16", None),
                r["metrics"]["parity"].__setitem__("undrafted_shas", {"copy_rewrite": "bbbbbbbbbbbbbbbb"}),
            ),
            lambda r: r["metrics"]["parity"].__setitem__("undrafted_shas", {}),
            lambda r: (
                r["metrics"]["c1"]["prompts"]["p1"].__setitem__("sha256", "a"),
                r["metrics"]["parity"].__setitem__("undrafted_shas", {"p1": "a"}),
            ),
        ]
        for idx, mutate in enumerate(cases):
            r = _base_valid_receipt()
            mutate(r)
            res = vr.validate_receipt_data(r)
            self.assertFalse(res["ok"], f"parity case {idx} should fail")
            self.assertTrue(any("parity_integrity" in f for f in res["hard_fails"]), res["hard_fails"])

    def test_rejects_waiver_privacy_and_concurrency_violations(self) -> None:
        # Non-waivable check waiver rejected
        r_waive = _base_valid_receipt()
        r_waive["metrics"]["roofline"]["waivers"] = [
            {"check": "swap_mb", "reason": "trying to waive non-waivable check"}
        ]
        self.assertFalse(vr.validate_receipt_data(r_waive)["ok"])

        # Glued private IP leak (no word boundary before 192.) rejected
        r_glued = _base_valid_receipt()
        r_glued["rig"]["name"] = "host_" + ".".join(("192", "168", "1", "55"))
        res_glued = vr.validate_receipt_data(r_glued)
        self.assertFalse(res_glued["ok"])
        self.assertTrue(any("privacy_hygiene" in f for f in res_glued["hard_fails"]))

        # Unicode-escaped private IP leak tested in isolation via CLI file parse
        with tempfile.TemporaryDirectory() as td:
            fp_esc = Path(td) / "escaped.json"
            raw_esc = json.dumps(_base_valid_receipt()).replace('"Test Rig"', '"box \\u003192.168.1.55"')
            fp_esc.write_text(raw_esc, encoding="utf-8")
            self.assertEqual(vr.main([str(fp_esc)]), 1)

            # Duplicate JSON key rejected
            fp_dup = Path(td) / "dup.json"
            raw_dup = json.dumps(_base_valid_receipt()).replace('"swap_mb": 0.0', '"swap_mb": 5.0, "swap_mb": 0.0')
            fp_dup.write_text(raw_dup, encoding="utf-8")
            self.assertEqual(vr.main([str(fp_dup)]), 1)

            # Non-finite 1e999 Gate 5 value rejected
            fp_inf = Path(td) / "inf_dvfs.json"
            raw_inf = json.dumps(_base_valid_receipt()).replace('"dvfs_droop_ratio": 1.02', '"dvfs_droop_ratio": 1e999')
            fp_inf.write_text(raw_inf, encoding="utf-8")
            self.assertEqual(vr.main([str(fp_inf)]), 1)

        # Missing required reserve_overflows rejected
        r_no_ovf = _base_valid_receipt()
        del r_no_ovf["metrics"]["memory"]["reserve_overflows"]
        self.assertFalse(vr.validate_receipt_data(r_no_ovf)["ok"])

        # Concurrency regression (C=8 < C=1) rejected
        r_conc = _base_valid_receipt()
        r_conc["metrics"]["concurrency"][1]["agg_tok_s"] = 50.0
        self.assertFalse(vr.validate_receipt_data(r_conc)["ok"])

    def test_fast_context_policy_and_capacity_proof(self) -> None:
        # 1. Missing 32K row is non-waivable even if prefill_roofline is waived
        r_only8k = _base_valid_receipt()
        del r_only8k["metrics"]["context"]["32k"]
        r_only8k["metrics"]["roofline"]["waivers"] = [{"check": "prefill_roofline", "reason": "trying to waive"}]
        res = vr.validate_receipt_data(r_only8k)
        self.assertFalse(res["ok"])
        self.assertTrue(any("context_policy" in hf for hf in res["hard_fails"]))

        # 2. 50% warm-cache gate applies identically to metrics.long_context[]
        r_lc = _base_valid_receipt()
        del r_lc["metrics"]["context"]
        r_lc["metrics"]["long_context"] = [
            {"label": "8K (K=6)", "prompt_tokens": 8192, "cold_ttft_s": 2.0, "warm_ttft_s": 0.2, "warm_cached_tokens": 8100, "exact_cold_warm_parity": True},
            {"label": "32K (K=6)", "prompt_tokens": 32768, "cold_ttft_s": 10.0, "warm_ttft_s": 6.0, "warm_cached_tokens": 32000, "exact_cold_warm_parity": True},
        ]
        res_lc = vr.validate_receipt_data(r_lc)
        self.assertFalse(res_lc["ok"])
        self.assertTrue(any("prefill_roofline" in hf and "32K" in hf for hf in res_lc["hard_fails"]))
        r_lc["metrics"]["long_context"][1]["warm_ttft_s"] = 0.5
        self.assertTrue(vr.validate_receipt_data(r_lc)["ok"])

        # 3. capacity_proof NOT required for max_context=139264, REQUIRED for >=262144 or claims_long_context=true
        r_139k = _base_valid_receipt()
        r_139k["config"]["max_context"] = 139264
        self.assertTrue(vr.validate_receipt_data(r_139k)["ok"])

        r_262k = _base_valid_receipt()
        r_262k["config"]["max_context"] = 262144
        res_262k = vr.validate_receipt_data(r_262k)
        self.assertFalse(res_262k["ok"])
        self.assertTrue(any("capacity_proof" in hf for hf in res_262k["hard_fails"]))

        r_262k["metrics"]["capacity_proof"] = {"context_tokens": 262144, "kv_alloc_gib": 38.4, "swap_mb": 0.0}
        self.assertTrue(vr.validate_receipt_data(r_262k)["ok"])

        r_262k_swap = _base_valid_receipt()
        r_262k_swap["claims_long_context"] = True
        r_262k_swap["metrics"]["capacity_proof"] = {"context_tokens": 262144, "kv_alloc_gib": 38.4, "swap_mb": 12.0}
        self.assertFalse(vr.validate_receipt_data(r_262k_swap)["ok"])

        # 4. P1-5 regressions: empty rows, tiny token counts, string max_context, under-claimed capacity_proof, 512K cold ban
        r_empty_ctx = _base_valid_receipt()
        r_empty_ctx["metrics"]["context"] = {"8k": {}, "32k": {}}
        self.assertFalse(vr.validate_receipt_data(r_empty_ctx)["ok"])

        r_tiny_ctx = _base_valid_receipt()
        r_tiny_ctx["metrics"]["context"]["8k"]["prompt_tokens"] = 64
        r_tiny_ctx["metrics"]["context"]["32k"]["prompt_tokens"] = 64
        self.assertFalse(vr.validate_receipt_data(r_tiny_ctx)["ok"])

        r_str_max = _base_valid_receipt()
        r_str_max["config"]["max_context"] = "524288"
        self.assertFalse(vr.validate_receipt_data(r_str_max)["ok"])

        r_underproof = _base_valid_receipt()
        r_underproof["config"]["max_context"] = 1048576
        r_underproof["metrics"]["capacity_proof"] = {"context_tokens": 262144, "kv_alloc_gib": 38.4, "swap_mb": 0.0}
        self.assertFalse(vr.validate_receipt_data(r_underproof)["ok"])

        r_512k_cold = _base_valid_receipt()
        r_512k_cold["metrics"]["context"]["512k"] = {
            "prompt_tokens": 524288,
            "cold_ttft_s": 900.0,
            "warm_ttft_s": 1.0,
            "exact_cold_warm_parity": True,
        }
        res_512k = vr.validate_receipt_data(r_512k_cold)
        self.assertFalse(res_512k["ok"])
        self.assertTrue(any("512K/1M cold prefill ban" in hf for hf in res_512k["hard_fails"]))

    def test_all_exported_catalog_receipts_report_honest_tier0_work_queue(self) -> None:
        cat = json.loads((REPO_ROOT / "models" / "catalog.json").read_text(encoding="utf-8"))
        active_receipts: list[Path] = []
        for m in cat["models"]:
            if m.get("lab_only"):
                continue
            for p in m.get("measured_receipts") or []:
                rp = REPO_ROOT / p
                self.assertTrue(rp.is_file(), f"catalog receipt missing on disk: {p}")
                active_receipts.append(rp)
        self.assertTrue(len(active_receipts) >= 1)
        results = []
        for rp in sorted(set(active_receipts)):
            raw = rp.read_text(encoding="utf-8")
            data = json.loads(raw, parse_constant=vr._reject_json_constant)
            res = vr.validate_receipt_data(data, raw_text=raw, name=rp.name, now_utc=FIXED_NOW)
            # Zero regressions on hard integrity invariants (privacy, swap, simulated cap, exact parity)
            for hf in res["hard_fails"]:
                gate = vr.extract_gate_name(hf)
                self.assertNotIn(
                    gate,
                    {"privacy_hygiene", "swap_mb", "simulated_cap_gib", "parity_integrity"},
                    f"{rp.name} hit integrity failure: {hf}",
                )
            results.append(res)
        by_gate = vr.summarize_failures_by_gate(results)
        # Active 0.2.0 exported catalog receipts have zero structural/integrity/thinking_mode/waiver gaps
        for cleared_gate in ("thinking_mode", "step_anatomy", "sim_host_bw_upper_bound", "waiver_policy"):
            self.assertNotIn(cleared_gate, by_gate, f"Active 0.2.0 receipt regressed on {cleared_gate}: {by_gate}")

    def test_optional_anchor_boolean_validation(self) -> None:
        r_false = _base_valid_receipt()
        r_false["anchor"] = False
        self.assertTrue(vr.validate_receipt_data(r_false)["ok"])
        r_bad = _base_valid_receipt()
        r_bad["anchor"] = "false"
        res_bad = vr.validate_receipt_data(r_bad)
        self.assertFalse(res_bad["ok"])
        self.assertTrue(any("anchor" in hf for hf in res_bad["hard_fails"]))

    def test_rejects_node_peak_above_cap_or_limit_gib(self) -> None:
        r_cap = _base_valid_receipt()
        r_cap["metrics"]["memory"]["nodes"][1]["peak_gib"] = 237.06
        r_cap["metrics"]["memory"]["nodes"][1]["cap_gib"] = 235.38
        res_cap = vr.validate_receipt_data(r_cap)
        self.assertFalse(res_cap["ok"])
        self.assertTrue(any("memory_cap_gib" in hf and "cap_gib" in hf for hf in res_cap["hard_fails"]))

        r_lim = _base_valid_receipt()
        r_lim["metrics"]["memory"]["nodes"][1]["peak_gib"] = 105.0
        r_lim["metrics"]["memory"]["nodes"][1]["limit_gib"] = 104.0
        res_lim = vr.validate_receipt_data(r_lim)
        self.assertFalse(res_lim["ok"])
        self.assertTrue(any("memory_cap_gib" in hf and "limit_gib" in hf for hf in res_lim["hard_fails"]))

    def test_rejects_per_gpu_peak_gib_above_per_rank_cap_or_limit(self) -> None:
        # Aggregate sum (230.0 <= 235.38) passes, but one rank exceeds 235.38 / 2 = 117.69 GiB
        r_cap = _base_valid_receipt()
        r_cap["topology"]["nodes"][0]["gpus"] = 2
        r_cap["metrics"]["memory"]["nodes"][0]["used_gib"] = 230.0
        r_cap["metrics"]["memory"]["nodes"][0]["peak_gib"] = 230.0
        r_cap["metrics"]["memory"]["nodes"][0]["cap_gib"] = 235.38
        r_cap["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = [111.0, 119.0]
        res_cap = vr.validate_receipt_data(r_cap)
        self.assertFalse(res_cap["ok"])
        self.assertTrue(
            any("memory_cap_gib" in hf and "per_gpu_peak_gib" in hf and "cap_gib/2" in hf for hf in res_cap["hard_fails"]),
            res_cap["hard_fails"],
        )

        # Aggregate sum passes limit_gib, but one rank exceeds limit_gib / 2
        r_lim = _base_valid_receipt()
        r_lim["topology"]["nodes"][0]["gpus"] = 2
        r_lim["metrics"]["memory"]["nodes"][0]["used_gib"] = 62.0
        r_lim["metrics"]["memory"]["nodes"][0]["peak_gib"] = 62.0
        r_lim["metrics"]["memory"]["nodes"][0]["limit_gib"] = 63.6
        r_lim["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = [32.1, 29.9]
        res_lim = vr.validate_receipt_data(r_lim)
        self.assertFalse(res_lim["ok"])
        self.assertTrue(
            any("memory_cap_gib" in hf and "per_gpu_peak_gib" in hf and "limit_gib/2" in hf for hf in res_lim["hard_fails"]),
            res_lim["hard_fails"],
        )

        # Both ranks within cap_gib / 2 and limit_gib / 2 pass cleanly
        r_ok = _base_valid_receipt()
        r_ok["topology"]["nodes"][0]["gpus"] = 2
        r_ok["topology"]["nodes"][0]["simulated"]["cap_gib"] = 63.6
        r_ok["metrics"]["memory"]["nodes"][0]["used_gib"] = 62.2
        r_ok["metrics"]["memory"]["nodes"][0]["peak_gib"] = 62.2
        r_ok["metrics"]["memory"]["nodes"][0]["cap_gib"] = 63.6
        r_ok["metrics"]["memory"]["nodes"][0]["limit_gib"] = 63.6
        r_ok["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = [31.34, 30.86]
        res_ok = vr.validate_receipt_data(r_ok)
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])

    def test_rejects_per_gpu_peak_gib_bypass_shapes(self) -> None:
        # 1. Non-list (or empty list) per_gpu_peak_gib rejected
        for bad_val in ("31.0,31.0", 62.0, {"0": 31.0}, []):
            r_nonlist = _base_valid_receipt()
            r_nonlist["topology"]["nodes"][0]["gpus"] = 2
            r_nonlist["topology"]["nodes"][0]["simulated"]["cap_gib"] = 63.6
            r_nonlist["metrics"]["memory"]["nodes"][0]["used_gib"] = 62.0
            r_nonlist["metrics"]["memory"]["nodes"][0]["peak_gib"] = 62.0
            r_nonlist["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = bad_val
            res_nl = vr.validate_receipt_data(r_nonlist)
            self.assertFalse(res_nl["ok"], f"expected fail for per_gpu_peak_gib={bad_val!r}")
            self.assertTrue(
                any("per_gpu_peak_gib must be a non-empty list" in hf for hf in res_nl["hard_fails"]),
                res_nl["hard_fails"],
            )

        # 2. Length mismatch against known gpus (e.g., 1 or 3 entries for gpus=2) rejected
        for bad_list in ([62.0], [20.6, 20.7, 20.7]):
            r_len = _base_valid_receipt()
            r_len["topology"]["nodes"][0]["gpus"] = 2
            r_len["topology"]["nodes"][0]["simulated"]["cap_gib"] = 63.6
            r_len["metrics"]["memory"]["nodes"][0]["used_gib"] = 62.0
            r_len["metrics"]["memory"]["nodes"][0]["peak_gib"] = 62.0
            r_len["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = bad_list
            res_len = vr.validate_receipt_data(r_len)
            self.assertFalse(res_len["ok"], f"expected length mismatch fail for {bad_list!r}")
            self.assertTrue(
                any("per_gpu_peak_gib length" in hf and "!= gpus=2" in hf for hf in res_len["hard_fails"]),
                res_len["hard_fails"],
            )

        # 3. Sum mismatch against peak_gib beyond max(0.5, 0.02 * peak_gib) rejected
        r_sum = _base_valid_receipt()
        r_sum["topology"]["nodes"][0]["gpus"] = 2
        r_sum["topology"]["nodes"][0]["simulated"]["cap_gib"] = 63.6
        r_sum["metrics"]["memory"]["nodes"][0]["used_gib"] = 62.0
        r_sum["metrics"]["memory"]["nodes"][0]["peak_gib"] = 62.0
        r_sum["metrics"]["memory"]["nodes"][0]["cap_gib"] = 63.6
        r_sum["metrics"]["memory"]["nodes"][0]["per_gpu_peak_gib"] = [25.0, 25.0]  # sum=50.0 vs peak=62.0
        res_sum = vr.validate_receipt_data(r_sum)
        self.assertFalse(res_sum["ok"])
        self.assertTrue(
            any("sum(per_gpu_peak_gib)" in hf and "disagrees with peak_gib" in hf for hf in res_sum["hard_fails"]),
            res_sum["hard_fails"],
        )

        # 4. Missing per_gpu_peak_gib on multi-GPU node (even non-simulated) rejected
        r_missing = _base_valid_receipt()
        del r_missing["topology"]["nodes"][0]["simulated"]
        r_missing["topology"]["nodes"][0]["gpus"] = 2
        r_missing["metrics"]["memory"]["nodes"][0]["used_gib"] = 173.33
        r_missing["metrics"]["memory"]["nodes"][0]["peak_gib"] = 173.33
        r_missing["metrics"]["memory"]["nodes"][0]["cap_gib"] = 191.2
        res_missing = vr.validate_receipt_data(r_missing)
        self.assertFalse(res_missing["ok"])
        self.assertTrue(
            any("multi-GPU node" in hf and "must record per_gpu_peak_gib list" in hf for hf in res_missing["hard_fails"]),
            res_missing["hard_fails"],
        )

    def test_worker_info_swap_crosscheck_and_honest_delta(self) -> None:
        # Non-zero pre-existing worker_info.swap_used_mb without swap_delta_mb + system_swap_used_mb MUST fail
        r_hidden = _base_valid_receipt()
        r_hidden["metrics"]["afd_stats_c1"] = {"worker_info": {"swap_used_mb": 2575.06}}
        r_hidden["metrics"]["afd_stats"] = {"worker_info": {"swap_used_mb": 2575.06}}
        res_hidden = vr.validate_receipt_data(r_hidden)
        self.assertFalse(res_hidden["ok"])
        self.assertTrue(any("swap_delta_mb" in hf for hf in res_hidden["hard_fails"]))
        self.assertTrue(any("system_swap_used_mb" in hf for hf in res_hidden["hard_fails"]))

        # Mid-run swap growth across afd_stats snapshots MUST fail even with swap_delta_mb == 0.0
        r_grew = _base_valid_receipt()
        r_grew["metrics"]["memory"]["swap_delta_mb"] = 0.0
        r_grew["metrics"]["memory"]["system_swap_used_mb"] = 2600.0
        r_grew["metrics"]["afd_stats_c1"] = {"worker_info": {"swap_used_mb": 2575.0}}
        r_grew["metrics"]["afd_stats"] = {"worker_info": {"swap_used_mb": 2600.0}}
        res_grew = vr.validate_receipt_data(r_grew)
        self.assertFalse(res_grew["ok"])
        self.assertTrue(any("grew during benchmark" in hf for hf in res_grew["hard_fails"]))

        # Truthful pre-existing OS swap disclosure with 0.0 swap_delta_mb and matching system_swap_used_mb passes
        r_honest = _base_valid_receipt()
        r_honest["metrics"]["memory"]["swap_delta_mb"] = 0.0
        r_honest["metrics"]["memory"]["system_swap_used_mb"] = 2575.06
        r_honest["metrics"]["afd_stats_c1"] = {"worker_info": {"swap_used_mb": 2575.06}}
        r_honest["metrics"]["afd_stats"] = {"worker_info": {"swap_used_mb": 2575.06}}
        res_honest = vr.validate_receipt_data(r_honest, now_utc=FIXED_NOW)
        self.assertTrue(res_honest["ok"], res_honest["hard_fails"])

    def test_tier0_fail_closed_former_silent_skip_paths(self) -> None:
        # 1. Missing metrics.breakdown -> hard fail (formerly silent skip)
        r_no_bd = _base_valid_receipt()
        del r_no_bd["metrics"]["breakdown"]
        res = vr.validate_receipt_data(r_no_bd, now_utc=FIXED_NOW)
        self.assertFalse(res["ok"])
        self.assertIn("breakdown", res["failing_gates"])
        self.assertIn("step_anatomy", res["failing_gates"])

        # 2. Missing step_anatomy inside breakdown -> hard fail
        r_no_sa = _base_valid_receipt()
        del r_no_sa["metrics"]["breakdown"]["step_anatomy"]
        res_sa = vr.validate_receipt_data(r_no_sa, now_utc=FIXED_NOW)
        self.assertFalse(res_sa["ok"])
        self.assertIn("step_anatomy", res_sa["failing_gates"])

        # 3. Impossible step_anatomy arithmetic (negative local_ms, gpu_ms > rpc_ms*1.05) -> hard fail
        r_bad_sa = _base_valid_receipt()
        r_bad_sa["metrics"]["breakdown"]["step_anatomy"]["rtx_local_ms"] = -0.5
        r_bad_sa["metrics"]["breakdown"]["step_anatomy"]["mac_gpu_ms"] = 10.0
        r_bad_sa["metrics"]["breakdown"]["step_anatomy"]["mac_rpc_ms"] = 8.0
        res_bad_sa = vr.validate_receipt_data(r_bad_sa, now_utc=FIXED_NOW)
        self.assertFalse(res_bad_sa["ok"])
        self.assertIn("step_anatomy", res_bad_sa["failing_gates"])

        # 4. Missing provenance (timestamp_utc, kernel_fingerprint, empirical_floors fields/batch_points) -> hard fail
        for mutate, desc in (
            (lambda d: d.pop("timestamp_utc"), "missing timestamp_utc"),
            (lambda d: d.pop("kernel_fingerprint"), "missing kernel_fingerprint"),
            (lambda d: d["metrics"]["roofline"].pop("empirical_floors"), "missing empirical_floors"),
            (lambda d: d["metrics"]["roofline"]["empirical_floors"].pop("chip_slug"), "missing chip_slug"),
            (lambda d: d["metrics"]["roofline"]["empirical_floors"].pop("quant_family"), "missing quant_family"),
            (lambda d: d["metrics"]["roofline"]["empirical_floors"].__setitem__("batch_points", []), "empty batch_points"),
        ):
            r = _base_valid_receipt()
            mutate(r)
            res_p = vr.validate_receipt_data(r, now_utc=FIXED_NOW)
            self.assertFalse(res_p["ok"], desc)
            self.assertIn("provenance", res_p["failing_gates"], f"{desc}: {res_p['hard_fails']}")

        # 5. Missing concurrency list -> hard fail
        r_no_conc = _base_valid_receipt()
        del r_no_conc["metrics"]["concurrency"]
        res_conc = vr.validate_receipt_data(r_no_conc, now_utc=FIXED_NOW)
        self.assertFalse(res_conc["ok"])
        self.assertIn("concurrency_scaling", res_conc["failing_gates"])

        # 6. Missing roofline -> hard fail
        r_no_rf = _base_valid_receipt()
        del r_no_rf["metrics"]["roofline"]
        res_rf = vr.validate_receipt_data(r_no_rf, now_utc=FIXED_NOW)
        self.assertFalse(res_rf["ok"])
        self.assertIn("roofline", res_rf["failing_gates"])

    def test_unified_context_accessor_context_and_long_context(self) -> None:
        # Missing both context and long_context -> fails closed
        rows, errs = vr.extract_context_rows({})
        self.assertEqual(rows, [])
        self.assertTrue(any("missing required context rows" in e for e in errs), errs)

        # Reads metrics.context{} cleanly
        rows_ctx, errs_ctx = vr.extract_context_rows(_base_valid_receipt()["metrics"])
        self.assertEqual(errs_ctx, [])
        self.assertEqual([r["source"] for r in rows_ctx], ["context", "context"])

        # Reads metrics.long_context[] cleanly and enforces warm_cached_tokens < 50%
        r_lc = _base_valid_receipt()
        del r_lc["metrics"]["context"]
        r_lc["metrics"]["long_context"] = [
            {"label": "8K", "prompt_tokens": 8192, "cold_ttft_s": 2.0, "warm_ttft_s": 0.2, "warm_cached_tokens": 8000, "exact_cold_warm_parity": True},
            {"label": "32K", "prompt_tokens": 32768, "cold_ttft_s": 8.0, "warm_ttft_s": 0.3, "warm_cached_tokens": 4000, "exact_cold_warm_parity": True},
        ]
        res_lc = vr.validate_receipt_data(r_lc, now_utc=FIXED_NOW)
        self.assertFalse(res_lc["ok"])
        self.assertIn("prefill_roofline", res_lc["failing_gates"])
        r_lc["metrics"]["long_context"][1]["warm_cached_tokens"] = 32000
        res_lc_ok = vr.validate_receipt_data(r_lc, now_utc=FIXED_NOW)
        self.assertTrue(res_lc_ok["ok"], res_lc_ok["hard_fails"])

        # Same warm_cached_tokens < 50% check fires on metrics.context{} too!
        r_ctx_miss = _base_valid_receipt()
        r_ctx_miss["metrics"]["context"]["32k"]["warm_cached_tokens"] = 1000
        res_ctx_miss = vr.validate_receipt_data(r_ctx_miss, now_utc=FIXED_NOW)
        self.assertFalse(res_ctx_miss["ok"])
        self.assertIn("prefill_roofline", res_ctx_miss["failing_gates"])

    def test_standalone_baseline_validation_mode(self) -> None:
        sb = _base_valid_standalone()
        res_ok = vr.validate_receipt_data(sb, now_utc=FIXED_NOW)
        self.assertEqual(res_ok["mode"], "standalone")
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])
        self.assertEqual(res_ok["exit_code"], 0)

        # Fail closed on every missing required field in standalone mode
        for mutate, expected_gate in (
            (lambda d: d["metrics"].pop("breakdown"), "breakdown"),
            (lambda d: d["metrics"]["breakdown"].pop("step_anatomy"), "step_anatomy"),
            (lambda d: d["metrics"].pop("context"), "context_policy"),
            (lambda d: d["engine"].pop("thinking_mode"), "thinking_mode"),
            (lambda d: d["engine"].pop("metal_tuning_table"), "provenance"),
            (lambda d: d["metrics"]["memory"].pop("mac_swap_used_mb"), "swap_mb"),
            (lambda d: d["metrics"].pop("roofline"), "roofline"),
            (lambda d: d["metrics"]["parity"].pop("status"), "parity_integrity"),
        ):
            mut = copy.deepcopy(sb)
            mutate(mut)
            res = vr.validate_receipt_data(mut, now_utc=FIXED_NOW)
            self.assertFalse(res["ok"], f"Expected standalone fail for {expected_gate}")
            self.assertIn(expected_gate, res["failing_gates"], f"Expected {expected_gate} in {res['hard_fails']}")

    def test_qwen4_drafter_net_and_opt_in_drafter(self) -> None:
        # 1. Qwen4 bundled pooled_tok_s vs undrafted_pooled_tok_s: faster passes, >5% slower fails, 1-5% slower warns
        r_q = _base_valid_receipt()
        del r_q["metrics"]["c1"]["drafter_on_tok_s"]
        del r_q["metrics"]["c1"]["drafter_off_tok_s"]
        r_q["metrics"]["c1"]["pooled_tok_s"] = 111.22
        r_q["metrics"]["c1"]["undrafted_pooled_tok_s"] = 71.88
        r_q["metrics"]["concurrency"] = [{"concurrency": 2, "agg_tok_s": 130.0}, {"concurrency": 8, "agg_tok_s": 140.0}]
        r_q["metrics"]["opt_in_drafter"] = {
            "id": "dflash2",
            "c1": {"pooled_tok_s": 148.59, "undrafted_pooled_tok_s": 71.88},
        }
        self.assertTrue(vr.validate_receipt_data(r_q, now_utc=FIXED_NOW)["ok"])

        # Bundled slower than undrafted by >5% -> hard fail
        r_slow_bundled = copy.deepcopy(r_q)
        r_slow_bundled["metrics"]["c1"]["pooled_tok_s"] = 65.0
        r_slow_bundled["metrics"]["c1"]["undrafted_pooled_tok_s"] = 71.88
        res_sb = vr.validate_receipt_data(r_slow_bundled, now_utc=FIXED_NOW)
        self.assertFalse(res_sb["ok"])
        self.assertIn("drafter_net", res_sb["failing_gates"])

        # Bundled slower than undrafted by 2% -> soft warn (exit code 2)
        r_warn_bundled = copy.deepcopy(r_q)
        r_warn_bundled["metrics"]["c1"]["pooled_tok_s"] = 70.0
        r_warn_bundled["metrics"]["c1"]["undrafted_pooled_tok_s"] = 71.88
        res_wb = vr.validate_receipt_data(r_warn_bundled, now_utc=FIXED_NOW)
        self.assertTrue(res_wb["ok"], res_wb["hard_fails"])
        self.assertEqual(res_wb["exit_code"], 2)
        self.assertIn("drafter_net", res_wb["warning_gates"])

        # Opt-in drafter (DFlash2) slower than bundled (MTP-1) -> hard fail!
        r_slow_opt = copy.deepcopy(r_q)
        r_slow_opt["metrics"]["opt_in_drafter"]["c1"]["pooled_tok_s"] = 95.0  # < 111.22 bundled!
        res_so = vr.validate_receipt_data(r_slow_opt, now_utc=FIXED_NOW)
        self.assertFalse(res_so["ok"])
        self.assertIn("drafter_net", res_so["failing_gates"])

        # Drafter claimed without ON/OFF pair -> fails closed instead of silent skip!
        r_missing_pair = _base_valid_receipt()
        del r_missing_pair["metrics"]["c1"]["drafter_on_tok_s"]
        del r_missing_pair["metrics"]["c1"]["drafter_off_tok_s"]
        r_missing_pair["config"]["copy_drafter"] = True
        res_mp = vr.validate_receipt_data(r_missing_pair, now_utc=FIXED_NOW)
        self.assertFalse(res_mp["ok"])
        self.assertIn("drafter_net", res_mp["failing_gates"])

    def test_numeric_expiring_waivers_and_anchor_ban(self) -> None:
        def _non_anchor_with_waiver(waiver: dict) -> dict:
            r = _base_valid_receipt()
            r["anchor"] = False
            r["metrics"]["roofline"]["dram_efficiency_pct"] = 40.0  # gap = 50 / 40 = 1.25x
            r["metrics"]["roofline"]["waivers"] = [waiver]
            return r

        valid_waiver = {
            "check": "dram_efficiency_pct",
            "reason": "Measured SLC inflation at B=1; B=4 reaches 80.6% DRAM.",
            "max_gap_ratio": 1.5,
            "issued_utc": "2026-12-01T00:00:00Z",
            "expires_utc": "2026-12-20T00:00:00Z",
        }

        # 1. Valid non-anchor numeric expiring waiver passes cleanly (exit 0)
        res_ok = vr.validate_receipt_data(_non_anchor_with_waiver(dict(valid_waiver)), now_utc=FIXED_NOW)
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])
        self.assertEqual(res_ok["exit_code"], 0)

        # 2. Performance waiver on anchor receipt -> HARD FAIL
        r_anchor = _non_anchor_with_waiver(dict(valid_waiver))
        r_anchor["anchor"] = True
        res_anchor = vr.validate_receipt_data(r_anchor, now_utc=FIXED_NOW)
        self.assertFalse(res_anchor["ok"])
        self.assertTrue(any("disallowed on anchor" in hf for hf in res_anchor["hard_fails"]), res_anchor["hard_fails"])

        # 3. Non-numeric or missing max_gap_ratio -> HARD FAIL
        for bad_bound in (None, "1.5x", "small", True):
            w = dict(valid_waiver)
            if bad_bound is None:
                del w["max_gap_ratio"]
            else:
                w["max_gap_ratio"] = bad_bound
            res = vr.validate_receipt_data(_non_anchor_with_waiver(w), now_utc=FIXED_NOW)
            self.assertFalse(res["ok"], f"Expected reject for max_gap_ratio={bad_bound!r}")
            self.assertIn("waiver_policy", res["failing_gates"])

        # 4. max_gap_ratio > 2.0 -> HARD FAIL
        w_gt2 = dict(valid_waiver, max_gap_ratio=2.1)
        res_gt2 = vr.validate_receipt_data(_non_anchor_with_waiver(w_gt2), now_utc=FIXED_NOW)
        self.assertFalse(res_gt2["ok"])
        self.assertIn("waiver_policy", res_gt2["failing_gates"])

        # 5. Actual gap > 2.0x -> HARD FAIL even with valid max_gap_ratio=2.0 waiver!
        r_big_gap = _base_valid_receipt()
        r_big_gap["anchor"] = False
        r_big_gap["metrics"]["roofline"]["empirical_floors"]["wire_coalescing_ratio"] = 5.5  # 5.5 / 2.5 = 2.2x > 2.0x!
        r_big_gap["metrics"]["roofline"]["waivers"] = [
            {
                "check": "wire_coalescing_ratio",
                "reason": "Attempting to waive >2.0x wire gap on non-anchor.",
                "max_gap_ratio": 2.0,
                "issued_utc": "2026-12-01T00:00:00Z",
                "expires_utc": "2026-12-20T00:00:00Z",
            }
        ]
        res_bg = vr.validate_receipt_data(r_big_gap, now_utc=FIXED_NOW)
        self.assertFalse(res_bg["ok"])
        self.assertIn("wire_coalescing_ratio", res_bg["failing_gates"])

        # 6. Expiry > 30 days from issued_utc -> HARD FAIL
        w_31d = dict(valid_waiver, expires_utc="2027-01-01T00:00:01Z")
        res_31d = vr.validate_receipt_data(_non_anchor_with_waiver(w_31d), now_utc=FIXED_NOW)
        self.assertFalse(res_31d["ok"])
        self.assertTrue(any("30-day" in hf for hf in res_31d["hard_fails"]), res_31d["hard_fails"])

        # 7. Expired waiver (expires_utc < now_utc) -> HARD FAIL
        w_exp = dict(valid_waiver, expires_utc="2026-12-05T00:00:00Z")
        res_exp = vr.validate_receipt_data(_non_anchor_with_waiver(w_exp), now_utc=FIXED_NOW)
        self.assertFalse(res_exp["ok"])
        self.assertTrue(any("EXPIRED" in hf for hf in res_exp["hard_fails"]), res_exp["hard_fails"])

        # 8. Missing expires_utc -> HARD FAIL
        w_noexp = dict(valid_waiver)
        del w_noexp["expires_utc"]
        res_noexp = vr.validate_receipt_data(_non_anchor_with_waiver(w_noexp), now_utc=FIXED_NOW)
        self.assertFalse(res_noexp["ok"])
        self.assertIn("waiver_policy", res_noexp["failing_gates"])

    def test_sim_host_bw_upper_bound_and_thinking_mode(self) -> None:
        # SIM receipt missing sim_host_bw_upper_bound_gbps -> FAIL
        r_no_bw = _base_valid_receipt()
        del r_no_bw["topology"]["nodes"][0]["simulated"]["sim_host_bw_upper_bound_gbps"]
        res_nbw = vr.validate_receipt_data(r_no_bw, now_utc=FIXED_NOW)
        self.assertFalse(res_nbw["ok"])
        self.assertIn("sim_host_bw_upper_bound", res_nbw["failing_gates"])

        # Non-SIM receipt does NOT require sim_host_bw_upper_bound_gbps -> PASS
        r_real = _base_valid_receipt()
        del r_real["topology"]["nodes"][0]["simulated"]
        r_real["rig"]["simulated"] = False
        self.assertTrue(vr.validate_receipt_data(r_real, now_utc=FIXED_NOW)["ok"])

        # Thinking mode: missing -> FAIL; invalid -> FAIL; valid forms -> PASS
        r_no_tm = _base_valid_receipt()
        del r_no_tm["config"]["thinking_mode"]
        res_ntm = vr.validate_receipt_data(r_no_tm, now_utc=FIXED_NOW)
        self.assertFalse(res_ntm["ok"])
        self.assertIn("thinking_mode", res_ntm["failing_gates"])

        for bad_tm in ("maybe", "budget:0", "budget:-10", "", 42):
            r_bad = _base_valid_receipt()
            r_bad["config"]["thinking_mode"] = bad_tm
            res_b = vr.validate_receipt_data(r_bad, now_utc=FIXED_NOW)
            self.assertFalse(res_b["ok"], f"Expected reject for thinking_mode={bad_tm!r}")
            self.assertIn("thinking_mode", res_b["failing_gates"])

        for good_tm in ("on", "off", "budget:2048", True, False):
            r_good = _base_valid_receipt()
            r_good["config"]["thinking_mode"] = good_tm
            self.assertTrue(vr.validate_receipt_data(r_good, now_utc=FIXED_NOW)["ok"], f"Expected pass for {good_tm!r}")

    def test_exit_code_2_blocks_preflight_on_anchors_only(self) -> None:
        from tools import preflight as preflight_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench").mkdir(parents=True)
            (root / "models").mkdir(parents=True)
            (root / "benchmarks" / "receipts").mkdir(parents=True)
            (root / "cli").symlink_to(REPO_ROOT / "cli")
            (root / "packages").symlink_to(REPO_ROOT / "packages")
            (root / "tools").symlink_to(REPO_ROOT / "tools")
            (root / "bench" / "validate_receipts.py").write_text(
                (REPO_ROOT / "bench" / "validate_receipts.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            # Authoritative anchor_receipts registry in models/catalog.json (D7)
            (root / "models" / "catalog.json").write_text(
                json.dumps(
                    {
                        "schema": "hybridafd.catalog.v1",
                        "anchor_receipts": {
                            "synthetic": ["benchmarks/receipts/anchor_warn.json"],
                        },
                        "models": [],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Soft-warning receipt (dram_efficiency_pct = 45 < 50 -> exit code 2, 0 hard fails)
            r_anchor = _base_valid_receipt()
            r_anchor["anchor"] = True
            r_anchor["metrics"]["roofline"]["dram_efficiency_pct"] = 45.0
            p_anchor = root / "benchmarks" / "receipts" / "anchor_warn.json"
            p_anchor.write_text(json.dumps(r_anchor, indent=2), encoding="utf-8")

            r_non_anchor = copy.deepcopy(r_anchor)
            r_non_anchor["id"] = "non-anchor-warn"
            r_non_anchor["anchor"] = False
            p_non = root / "benchmarks" / "receipts" / "non_anchor_warn.json"
            p_non.write_text(json.dumps(r_non_anchor, indent=2), encoding="utf-8")

            # Direct CLI returns exit code 2 (soft warn)
            self.assertEqual(vr.main([str(p_anchor)]), 2)
            self.assertEqual(vr.main([str(p_non)]), 2)

            # check_receipt_lane: exit 2 -> FAIL on anchor, WARN on non-anchor!
            def _fake_run(cmd, **kwargs):
                cmd_s = " ".join(str(c) for c in cmd)
                if "validate_receipts.py" in cmd_s:
                    return subprocess.CompletedProcess(cmd, 2, stdout="[WARN] dram_efficiency_pct\n", stderr="")
                if "gate5_roofline.py" in cmd_s:
                    return subprocess.CompletedProcess(cmd, 2, stdout="[GATE5:WARN]\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            # Create stub gate5_roofline.py so check_receipt_lane exercises both hooks
            (root / "bench" / "gate5_roofline.py").write_text("# stub\n", encoding="utf-8")
            checks_anchor = preflight_mod.check_receipt_lane([p_anchor], root, check_tiles=False, run_fn=_fake_run)
            chk_a_map = {c["id"]: c["status"] for c in checks_anchor}
            self.assertEqual(chk_a_map["tier0_validate_receipt:anchor_warn.json"], "fail", checks_anchor)
            self.assertEqual(chk_a_map["gate5_roofline:anchor_warn.json"], "fail", checks_anchor)

            checks_non = preflight_mod.check_receipt_lane([p_non], root, check_tiles=False, run_fn=_fake_run)
            chk_n_map = {c["id"]: c["status"] for c in checks_non}
            self.assertEqual(chk_n_map["tier0_validate_receipt:non_anchor_warn.json"], "warn", checks_non)
            self.assertEqual(chk_n_map["gate5_roofline:non_anchor_warn.json"], "warn", checks_non)

            # check_anchor_receipts_tier0 blocks on exit code 2 from an anchor receipt
            t0_res = preflight_mod.check_anchor_receipts_tier0(root)
            self.assertEqual(t0_res["status"], "fail", t0_res)
            self.assertEqual(t0_res["details"]["exit_code"], 2, t0_res)

            # Fix the anchor warning -> check_anchor_receipts_tier0 passes cleanly (non-anchor warn ignored)
            r_anchor["metrics"]["roofline"]["dram_efficiency_pct"] = 85.0
            p_anchor.write_text(json.dumps(r_anchor, indent=2), encoding="utf-8")
            t0_ok = preflight_mod.check_anchor_receipts_tier0(root)
            self.assertEqual(t0_ok["status"], "pass", t0_ok)

    def test_cli_summary_by_gate_and_include_baselines(self) -> None:
        cat = json.loads((REPO_ROOT / "models" / "catalog.json").read_text(encoding="utf-8"))
        has_lab_anchors = bool(cat.get("lab_anchor_receipts"))
        expected_min = 17 if has_lab_anchors else 9
        expected_total = len(list((REPO_ROOT / "benchmarks" / "receipts").glob("*.json"))) + len(
            list((REPO_ROOT / "benchmarks" / "baselines").glob("*.json"))
        )
        self.assertGreaterEqual(expected_total, expected_min)
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "bench" / "validate_receipts.py"),
                str(REPO_ROOT / "benchmarks" / "receipts"),
                "--include-baselines",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["checked"], expected_total)
        self.assertIn("failures_by_gate", payload)
        self.assertIn(proc.returncode, (0, 2))
        self.assertEqual(payload["failed"], 0)
        self.assertEqual(len(payload["failures_by_gate"]), 0)

    def test_p1_1_waiver_future_issued_and_future_receipt_timestamp_bypass(self) -> None:
        # Security regression #1: future issued_utc=2027-11-01 + expires_utc=2027-12-01 (30d window in future!)
        r_fut_w = _base_valid_receipt()
        r_fut_w["anchor"] = False
        r_fut_w["metrics"]["roofline"]["dram_efficiency_pct"] = 40.0
        r_fut_w["metrics"]["roofline"]["waivers"] = [
            {
                "check": "dram_efficiency_pct",
                "reason": "Future-dated waiver attempting to smuggle far-future expiry.",
                "max_gap_ratio": 1.5,
                "issued_utc": "2027-11-01T00:00:00Z",
                "expires_utc": "2027-12-01T00:00:00Z",
            }
        ]
        res_fw = vr.validate_receipt_data(r_fut_w, now_utc=FIXED_NOW)
        self.assertFalse(res_fw["ok"])
        self.assertIn("waiver_policy", res_fw["failing_gates"])

        # Security regression #2: future receipt timestamp_utc=2030-01-01 + waiver inheriting receipt timestamp
        r_fut_ts = _base_valid_receipt()
        r_fut_ts["anchor"] = False
        r_fut_ts["timestamp_utc"] = "2030-01-01T00:00:00Z"
        r_fut_ts["metrics"]["roofline"]["dram_efficiency_pct"] = 40.0
        r_fut_ts["metrics"]["roofline"]["waivers"] = [
            {
                "check": "dram_efficiency_pct",
                "reason": "Smuggled via future receipt timestamp_utc.",
                "max_gap_ratio": 1.5,
                "expires_utc": "2030-01-20T00:00:00Z",
            }
        ]
        res_fts = vr.validate_receipt_data(r_fut_ts, now_utc=FIXED_NOW)
        self.assertFalse(res_fts["ok"])
        self.assertIn("provenance", res_fts["failing_gates"])
        self.assertIn("waiver_policy", res_fts["failing_gates"])

        # Security regression #3: expires_utc > now + 30d even with issued_utc == now
        r_31_now = _base_valid_receipt()
        r_31_now["anchor"] = False
        r_31_now["metrics"]["roofline"]["dram_efficiency_pct"] = 40.0
        r_31_now["metrics"]["roofline"]["waivers"] = [
            {
                "check": "dram_efficiency_pct",
                "reason": "Expires 35 days from now.",
                "max_gap_ratio": 1.5,
                "issued_utc": "2026-12-06T12:00:00Z",
                "expires_utc": "2027-01-10T12:00:00Z",
            }
        ]
        res_31 = vr.validate_receipt_data(r_31_now, now_utc=FIXED_NOW)
        self.assertFalse(res_31["ok"])
        self.assertIn("waiver_policy", res_31["failing_gates"])

    def test_p1_2_drafter_official_string_and_explicit_declaration(self) -> None:
        # Exact real Qwen4 string ("Official bundled MTP-1 (primary) + Opt-In DFlash2") must NEVER match "off"!
        sb = _base_valid_standalone()
        sb["engine"]["speculative_decoding"] = "Official bundled MTP-1 (primary) + Opt-In DFlash2"
        del sb["metrics"]["c1"]["undrafted_pooled_tok_s"]
        del sb["metrics"]["opt_in_drafter"]
        res_q4 = vr.validate_receipt_data(sb, now_utc=FIXED_NOW)
        self.assertFalse(res_q4["ok"])
        self.assertIn("drafter_net", res_q4["failing_gates"])

        # Same real string with opt_in_drafter still present (opt_in_vs_bundled must NOT mask missing undrafted!)
        sb_opt = _base_valid_standalone()
        sb_opt["engine"]["speculative_decoding"] = "Official bundled MTP-1 (primary) + Opt-In DFlash2"
        del sb_opt["metrics"]["c1"]["undrafted_pooled_tok_s"]
        del sb_opt["metrics"]["opt_in_drafter"]["c1"]["undrafted_pooled_tok_s"]
        res_q4_opt = vr.validate_receipt_data(sb_opt, now_utc=FIXED_NOW)
        self.assertFalse(res_q4_opt["ok"])
        self.assertIn("drafter_net", res_q4_opt["failing_gates"])

        # Omitted drafter declaration altogether -> fail closed (just like thinking_mode!)
        r_no_decl = _base_valid_receipt()
        del r_no_decl["metrics"]["c1"]["drafter_on_tok_s"]
        del r_no_decl["metrics"]["c1"]["drafter_off_tok_s"]
        del r_no_decl["metrics"]["c1"]["exact_vs_undrafted"]
        res_nd = vr.validate_receipt_data(r_no_decl, now_utc=FIXED_NOW)
        self.assertFalse(res_nd["ok"])
        self.assertIn("drafter_net", res_nd["failing_gates"])

        # Explicit "none" / "off" / copy_drafter=False declaration -> passes cleanly
        for setter in (
            lambda d: d["config"].__setitem__("speculative_decoding", "none"),
            lambda d: d["config"].__setitem__("speculative_decoding", "off"),
            lambda d: d["config"].__setitem__("copy_drafter", False),
            lambda d: d["metrics"].__setitem__("drafter", "none"),
        ):
            r_off = copy.deepcopy(r_no_decl)
            setter(r_off)
            res_off = vr.validate_receipt_data(r_off, now_utc=FIXED_NOW)
            self.assertTrue(res_off["ok"], f"Expected explicit undrafted declaration to pass, got {res_off['hard_fails']}")

    def test_p1_3_closed_silent_skip_paths_every_bypass_fails_closed(self) -> None:
        # 1. metrics.concurrency: [{}], ["x"], C=4-only, string agg_tok_s -> ALL hard-fail!
        for bad_conc, desc in (
            ([{}], "concurrency=[{}]"),
            (["x"], "concurrency=['x']"),
            ([{"concurrency": 4, "agg_tok_s": 120.0}], "concurrency C=4-only"),
            ([{"concurrency": 2, "agg_tok_s": "120.0"}, {"concurrency": 8, "agg_tok_s": "155.0"}], "string agg_tok_s"),
        ):
            r = _base_valid_receipt()
            r["metrics"]["concurrency"] = bad_conc
            res = vr.validate_receipt_data(r, now_utc=FIXED_NOW)
            self.assertFalse(res["ok"], f"Expected hard fail for {desc}")
            self.assertIn("concurrency_scaling", res["failing_gates"], f"{desc}: {res['hard_fails']}")

        # 2. hybrid step_anatomy: {"c1_step_ms": 5} (missing local/rpc/gpu components) -> hard fail!
        r_sa_min = _base_valid_receipt()
        r_sa_min["metrics"]["breakdown"]["step_anatomy"] = {"c1_step_ms": 5}
        res_sa = vr.validate_receipt_data(r_sa_min, now_utc=FIXED_NOW)
        self.assertFalse(res_sa["ok"])
        self.assertIn("step_anatomy", res_sa["failing_gates"])

        # 3. hybrid breakdown.workers: [{}] -> hard fail!
        r_w_empty = _base_valid_receipt()
        r_w_empty["metrics"]["breakdown"]["workers"] = [{}]
        res_we = vr.validate_receipt_data(r_w_empty, now_utc=FIXED_NOW)
        self.assertFalse(res_we["ok"])
        self.assertIn("breakdown", res_we["failing_gates"])

        # 4. standalone breakdown.step_ms: 0 -> hard fail!
        sb_zero = _base_valid_standalone()
        sb_zero["metrics"]["breakdown"]["step_ms"] = 0
        res_sz = vr.validate_receipt_data(sb_zero, now_utc=FIXED_NOW)
        self.assertFalse(res_sz["ok"])
        self.assertIn("breakdown", res_sz["failing_gates"])

        # 5. removed roofline fields -> hard fail!
        for mutate, expected_gate, desc in (
            (lambda d: d["metrics"]["roofline"].pop("dram_efficiency_pct"), "gate5_roofline", "removed dram_efficiency_pct"),
            (lambda d: d["metrics"]["roofline"].pop("live_dram_efficiency_pct"), "live_dram_eff", "removed live_dram_efficiency_pct"),
            (lambda d: d["metrics"]["roofline"]["empirical_floors"].pop("dvfs_droop_ratio"), "dvfs_droop_ratio", "removed dvfs_droop_ratio"),
            (lambda d: d["metrics"]["roofline"]["empirical_floors"].pop("wire_coalescing_ratio"), "wire_coalescing_ratio", "removed wire_coalescing_ratio"),
        ):
            r_rf = _base_valid_receipt()
            mutate(r_rf)
            res_rf = vr.validate_receipt_data(r_rf, now_utc=FIXED_NOW)
            self.assertFalse(res_rf["ok"], f"Expected hard fail for {desc}")
            self.assertIn(expected_gate, res_rf["failing_gates"], f"{desc}: {res_rf['hard_fails']}")

        sb_no_dram = _base_valid_standalone()
        del sb_no_dram["metrics"]["roofline"]["dram_efficiency_pct"]
        res_sbd = vr.validate_receipt_data(sb_no_dram, now_utc=FIXED_NOW)
        self.assertFalse(res_sbd["ok"])
        self.assertIn("gate5_roofline", res_sbd["failing_gates"])

        # 6. empirical_floors.batch_points: [{}] -> hard fail!
        r_bp_empty = _base_valid_receipt()
        r_bp_empty["metrics"]["roofline"]["empirical_floors"]["batch_points"] = [{}]
        res_bp = vr.validate_receipt_data(r_bp_empty, now_utc=FIXED_NOW)
        self.assertFalse(res_bp["ok"])
        self.assertIn("provenance", res_bp["failing_gates"])

        # 7. stripped non-8k/32k context row -> hard fail!
        r_16k_stripped = _base_valid_receipt()
        r_16k_stripped["metrics"]["context"]["16k"] = {"prompt_tokens": 16384}
        res_16k = vr.validate_receipt_data(r_16k_stripped, now_utc=FIXED_NOW)
        self.assertFalse(res_16k["ok"])
        self.assertIn("context_policy", res_16k["failing_gates"])

        # 8. missing warm_cached_tokens on long-context row -> hard fail!
        r_no_wc = _base_valid_receipt()
        del r_no_wc["metrics"]["context"]["32k"]["warm_cached_tokens"]
        res_wc = vr.validate_receipt_data(r_no_wc, now_utc=FIXED_NOW)
        self.assertFalse(res_wc["ok"])
        self.assertIn("prefill_roofline", res_wc["failing_gates"])

    def test_p1_4_authoritative_d7_anchor_registry_and_fail_closed_zero_anchors(self) -> None:
        from tools import preflight as preflight_mod

        # (a) Self-attested anchor=false on a registered D7 anchor CANNOT opt out of anchor enforcement
        #     and MUST hard-fail anchor_registry_mismatch + anchor waiver ban!
        r_tampered = _base_valid_receipt()
        r_tampered["anchor"] = False
        r_tampered["metrics"]["roofline"]["dram_efficiency_pct"] = 40.0
        r_tampered["metrics"]["roofline"]["waivers"] = [
            {
                "check": "dram_efficiency_pct",
                "reason": "Attempting to opt out of D7 anchor via self-attested anchor=false.",
                "max_gap_ratio": 1.5,
                "issued_utc": "2026-12-01T00:00:00Z",
                "expires_utc": "2026-12-20T00:00:00Z",
            }
        ]
        auth_registry, reg_err = vr.load_authoritative_anchor_registry(REPO_ROOT)
        self.assertIsNone(reg_err)
        live_anchor_rel = sorted(
            p for p in (auth_registry or set()) if p.startswith("benchmarks/receipts/")
        )[0]
        res_t = vr.validate_receipt_data(
            r_tampered,
            rel_path=live_anchor_rel,
            repo_root=REPO_ROOT,
            now_utc=FIXED_NOW,
        )
        self.assertTrue(res_t["anchor"], "Authoritative catalog D7 anchor MUST override receipt anchor=false")
        self.assertFalse(res_t["ok"])
        self.assertIn("anchor_registry_mismatch", res_t["failing_gates"])
        self.assertIn("waiver_policy", res_t["failing_gates"])

        # (b) Qwen4 hybrid 2x1M receipt resolves as NON-anchor per D7 (passes cleanly with anchor=false,
        #     and fails anchor_registry_mismatch if tampered to self-attest anchor=true).
        q4_rel = "benchmarks/archive/receipts/qwen4_35b_bf16_1x6000_m5ultra_1m.json"
        if (REPO_ROOT / q4_rel).is_file():
            q4_data = vr.unpack(json.loads((REPO_ROOT / q4_rel).read_text(encoding="utf-8")))
            q4_fixed_now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
            res_q4 = vr.validate_receipt_data(q4_data, rel_path=q4_rel, repo_root=REPO_ROOT, now_utc=q4_fixed_now)
            self.assertFalse(res_q4["anchor"], "Qwen4 hybrid receipt MUST resolve as non-anchor per D7")
            self.assertTrue(res_q4["ok"], f"Re-certified Qwen4 hybrid 2x1M receipt must pass Gate 5: {res_q4}")
            q4_tampered = dict(q4_data)
            q4_tampered["anchor"] = True
            res_q4_tampered = vr.validate_receipt_data(
                q4_tampered, rel_path=q4_rel, repo_root=REPO_ROOT, now_utc=q4_fixed_now
            )
            self.assertFalse(res_q4_tampered["anchor"], "Authoritative D7 registry MUST override tampered anchor=true")
            self.assertIn("anchor_registry_mismatch", res_q4_tampered["failing_gates"])

        # (c) Empty / missing anchor_receipts registry in check_anchor_receipts_tier0 MUST fail closed (NEVER skipped!)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench").mkdir(parents=True)
            (root / "models").mkdir(parents=True)
            (root / "bench" / "validate_receipts.py").write_text(
                (REPO_ROOT / "bench" / "validate_receipts.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            # Missing catalog.json -> fail (NOT skipped)
            res_nocat = preflight_mod.check_anchor_receipts_tier0(root)
            self.assertEqual(res_nocat["status"], "fail", res_nocat)

            # Empty anchor_receipts -> fail (NOT skipped)
            (root / "models" / "catalog.json").write_text(
                json.dumps({"schema": "hybridafd.catalog.v1", "anchor_receipts": {}, "models": []}),
                encoding="utf-8",
            )
            res_empty = preflight_mod.check_anchor_receipts_tier0(root)
            self.assertEqual(res_empty["status"], "fail", res_empty)

            # Registered anchor missing on disk -> fail (NOT skipped)
            (root / "models" / "catalog.json").write_text(
                json.dumps({
                    "schema": "hybridafd.catalog.v1",
                    "anchor_receipts": {"qwen4": ["benchmarks/baselines/missing_anchor.json"]},
                    "models": [],
                }),
                encoding="utf-8",
            )
            res_miss = preflight_mod.check_anchor_receipts_tier0(root)
            self.assertEqual(res_miss["status"], "fail", res_miss)
            self.assertIn("benchmarks/baselines/missing_anchor.json", res_miss["details"]["missing_anchors"])

    def test_p2_waiver_hardening_and_schema_based_baseline_classification(self) -> None:
        from tools import preflight as preflight_mod

        valid_w = {
            "check": "dram_efficiency_pct",
            "reason": "Measured SLC inflation at B=1; B=4 reaches 80.6% DRAM.",
            "max_gap_ratio": 1.5,
            "issued_utc": "2026-12-01T00:00:00Z",
            "expires_utc": "2026-12-20T00:00:00Z",
        }

        # 1. Unknown waiver check name -> hard fail
        r_unk = _base_valid_receipt()
        r_unk["anchor"] = False
        r_unk["metrics"]["roofline"]["waivers"] = [dict(valid_w, check="made_up_check")]
        res_unk = vr.validate_receipt_data(r_unk, now_utc=FIXED_NOW)
        self.assertFalse(res_unk["ok"])
        self.assertIn("waiver_policy", res_unk["failing_gates"])

        # 2. Duplicate waiver for same check -> hard fail
        r_dup = _base_valid_receipt()
        r_dup["anchor"] = False
        r_dup["metrics"]["roofline"]["waivers"] = [dict(valid_w), dict(valid_w, max_gap_ratio=1.8)]
        res_dup = vr.validate_receipt_data(r_dup, now_utc=FIXED_NOW)
        self.assertFalse(res_dup["ok"])
        self.assertIn("waiver_policy", res_dup["failing_gates"])

        # 3. roofline.status == "waived" without valid waiver -> hard fail (and on anchor -> hard fail!)
        r_w_empty = _base_valid_receipt()
        r_w_empty["anchor"] = False
        r_w_empty["metrics"]["roofline"]["status"] = "waived"
        r_w_empty["metrics"]["roofline"]["waivers"] = []
        res_we = vr.validate_receipt_data(r_w_empty, now_utc=FIXED_NOW)
        self.assertFalse(res_we["ok"])
        self.assertIn("waiver_policy", res_we["failing_gates"])

        r_w_anchor = _base_valid_receipt()
        r_w_anchor["anchor"] = True
        r_w_anchor["metrics"]["roofline"]["status"] = "waived"
        res_wa = vr.validate_receipt_data(r_w_anchor, now_utc=FIXED_NOW)
        self.assertFalse(res_wa["ok"])
        self.assertIn("waiver_policy", res_wa["failing_gates"])

        # 4. Schema-based baseline classification in tools/preflight.py:
        #    a hybridafd.benchmark.v1 file dropped under benchmarks/baselines/ MUST NOT be classified standalone!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir = root / "benchmarks" / "baselines"
            bdir.mkdir(parents=True)
            fake_bl = bdir / "smuggled_hybrid.json"
            fake_bl.write_text(json.dumps(_base_valid_receipt(), indent=2), encoding="utf-8")
            self.assertFalse(preflight_mod._is_baseline_json(fake_bl))
            chks = preflight_mod.check_receipt_lane([fake_bl], root, check_tiles=False)
            chk_map = {c["id"]: c["status"] for c in chks}
            self.assertEqual(chk_map.get("baseline_schema:smuggled_hybrid.json"), "fail", chks)

    def test_p2_2_missing_or_null_anchor_registry_fails_closed_for_in_repo_files(self) -> None:
        try:
            from bench import gate5_roofline as g5
        except ImportError:
            g5 = None
        from cli.catalog import Catalog, CatalogValidationError, validate_catalog

        # 1. cli/catalog.py MUST fail closed when anchor_receipts is missing, null, or empty
        base_cat = copy.deepcopy(Catalog.load().data)
        cat_no_key = copy.deepcopy(base_cat)
        cat_no_key.pop("anchor_receipts", None)
        with self.assertRaises(CatalogValidationError):
            validate_catalog(cat_no_key)

        cat_null = copy.deepcopy(base_cat)
        cat_null["anchor_receipts"] = None
        with self.assertRaises(CatalogValidationError):
            validate_catalog(cat_null)

        cat_empty = copy.deepcopy(base_cat)
        cat_empty["anchor_receipts"] = {}
        with self.assertRaises(CatalogValidationError):
            validate_catalog(cat_empty)

        # 2. Fail-closed guard: catalog without anchor_receipts (or null, or missing catalog.json)
        #    + in-repo receipt with anchor=false and perf waiver -> MUST hard-fail in BOTH validators!
        waiver_rec = _base_valid_receipt()
        waiver_rec["anchor"] = False
        waiver_rec["metrics"]["roofline"]["dram_efficiency_pct"] = 40.0
        waiver_rec["metrics"]["roofline"]["waivers"] = [
            {
                "check": "dram_efficiency_pct",
                "reason": "Measured ablation attempting to smuggle perf waiver via missing registry",
                "evidence": "ablation_v2.json",
                "max_gap_ratio": 1.5,
                "issued_utc": "2026-12-01T00:00:00Z",
                "expires_utc": "2026-12-20T00:00:00Z",
            }
        ]
        for cat_payload, desc in (
            ({"schema": "hybridafd.catalog.v1", "models": []}, "missing anchor_receipts key"),
            ({"schema": "hybridafd.catalog.v1", "anchor_receipts": None, "models": []}, "null anchor_receipts"),
            (None, "missing models/catalog.json"),
        ):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                rdir = root / "benchmarks" / "receipts"
                rdir.mkdir(parents=True)
                if cat_payload is not None:
                    (root / "models").mkdir(parents=True)
                    (root / "models" / "catalog.json").write_text(json.dumps(cat_payload), encoding="utf-8")
                rp = rdir / "in_repo_test.json"
                rp.write_text(json.dumps(waiver_rec, indent=2), encoding="utf-8")

                # Direct API check
                res_vr = vr.validate_receipt_data(
                    waiver_rec,
                    rel_path="benchmarks/receipts/in_repo_test.json",
                    repo_root=root,
                    now_utc=FIXED_NOW,
                )
                self.assertTrue(res_vr["anchor"], f"{desc}: must fail closed as anchor=True")
                self.assertFalse(res_vr["ok"], f"{desc}: must hard-fail")
                self.assertIn("anchor_registry_missing", res_vr["failing_gates"], f"{desc}: {res_vr['hard_fails']}")
                self.assertIn("waiver_policy", res_vr["failing_gates"], f"{desc}: {res_vr['hard_fails']}")

                # CLI path resolution check
                self.assertEqual(vr.main([str(rp)]), 1, f"{desc}: CLI must exit 1")

                # Gate 5 check (lab-only module; gracefully skipped when absent in public exports)
                if g5 is not None:
                    res_g5 = g5.evaluate_gate5(
                        waiver_rec,
                        rel_path="benchmarks/receipts/in_repo_test.json",
                        repo_root=root,
                        now_utc=FIXED_NOW,
                    )
                    self.assertEqual(res_g5["exit_code"], 1, f"{desc}: Gate 5 must exit 1")
                    self.assertIn("anchor_registry_missing", [f["check"] for f in res_g5["hard_fails"]])

        # 3. Genuinely out-of-repo file (/tmp/...) MUST NOT get a spurious anchor_registry_mismatch against REPO_ROOT
        with tempfile.TemporaryDirectory() as td:
            ext_p = Path(td) / "external_receipt.json"
            r_ext = _base_valid_receipt()
            r_ext["anchor"] = True
            ext_p.write_text(json.dumps(r_ext, indent=2), encoding="utf-8")
            res_ext = vr.validate_receipt_data(
                r_ext,
                rel_path=str(ext_p.resolve()),
                repo_root=REPO_ROOT,
                now_utc=FIXED_NOW,
            )
            self.assertTrue(res_ext["ok"], res_ext["hard_fails"])
            self.assertNotIn("anchor_registry_mismatch", res_ext["failing_gates"])
            self.assertNotIn("anchor_registry_missing", res_ext["failing_gates"])

    def test_p2_3_drafter_net_regex_parallel_pairs_and_opt_in_schema(self) -> None:
        # 1. Exact disabled regex: "None (exact native Metal 4 ...)" still disabled,
        #    while deceptive prefixes MUST NOT match disabled and MUST hard-fail when ON/OFF is missing!
        sb_none = _base_valid_standalone()
        sb_none["engine"]["speculative_decoding"] = "None (exact native Metal 4 NVFP4/FP8/BF16 + NAX decode)"
        del sb_none["metrics"]["c1"]["undrafted_pooled_tok_s"]
        del sb_none["metrics"]["opt_in_drafter"]
        sb_none["metrics"]["parity"] = {"status": "exact"}
        res_none = vr.validate_receipt_data(sb_none, now_utc=FIXED_NOW)
        self.assertTrue(res_none["ok"], res_none["hard_fails"])

        for sneaky in (
            "off-by-default MTP-1 now ON",
            "undrafted+MTP-1",
            "0.5 MTP-1 + DFlash2",
        ):
            sb_bad = copy.deepcopy(sb_none)
            sb_bad["engine"]["speculative_decoding"] = sneaky
            res_bad = vr.validate_receipt_data(sb_bad, now_utc=FIXED_NOW)
            self.assertFalse(res_bad["ok"], f"Expected hard fail for {sneaky!r}")
            self.assertIn("drafter_net", res_bad["failing_gates"], f"{sneaky!r}: {res_bad['hard_fails']}")

        # 2. metrics.drafter={on: 100, off: 50} MUST NEVER suppress checking pooled_tok_s < undrafted_pooled_tok_s!
        r_mask = _base_valid_receipt()
        r_mask["metrics"]["c1"].pop("drafter_on_tok_s", None)
        r_mask["metrics"]["c1"].pop("drafter_off_tok_s", None)
        r_mask["metrics"]["c1"]["pooled_tok_s"] = 85.0
        r_mask["metrics"]["c1"]["undrafted_pooled_tok_s"] = 120.0
        r_mask["metrics"]["drafter"] = {"on_tok_s": 100.0, "off_tok_s": 50.0}
        res_mask = vr.validate_receipt_data(r_mask, now_utc=FIXED_NOW)
        self.assertFalse(res_mask["ok"])
        self.assertIn("drafter_net", res_mask["failing_gates"])

        # 3. Non-dict metrics.opt_in_drafter="bad" MUST hard-fail schema validation!
        r_opt_bad = _base_valid_receipt()
        r_opt_bad["metrics"]["opt_in_drafter"] = "bad"
        res_opt_bad = vr.validate_receipt_data(r_opt_bad, now_utc=FIXED_NOW)
        self.assertFalse(res_opt_bad["ok"])
        self.assertIn("schema", res_opt_bad["failing_gates"])

    def test_p3_step_anatomy_zero_sum_hard_fails_hybrid_and_standalone(self) -> None:
        # Hybrid: local/rpc/gpu all 0 while c1_step_ms > 0 -> hard-fail step_anatomy!
        r_zero = _base_valid_receipt()
        r_zero["metrics"]["breakdown"]["step_anatomy"] = {
            "c1_step_ms": 20.0,
            "c1_coord_local_ms": 0.0,
            "c1_mac_rpc_ms_42L": 0.0,
            "c1_mac_gpu_ms_42L": 0.0,
        }
        res_hz = vr.validate_receipt_data(r_zero, now_utc=FIXED_NOW)
        self.assertFalse(res_hz["ok"])
        self.assertIn("step_anatomy", res_hz["failing_gates"])

        # Standalone: component timing 0 while c1_step_ms > 0 -> hard-fail step_anatomy!
        sb_zero = _base_valid_standalone()
        sb_zero["metrics"]["breakdown"]["step_anatomy"] = {
            "c1_step_ms": 11.7,
            "metal_local_ms": 0.0,
        }
        res_sz = vr.validate_receipt_data(sb_zero, now_utc=FIXED_NOW)
        self.assertFalse(res_sz["ok"])
        self.assertIn("step_anatomy", res_sz["failing_gates"])

    def test_p1a_validate_receipts_and_gate5_reject_unbounded_waivers(self) -> None:
        # Verify validate_receipts ALSO enforces max_gap_ratio=1.0 and 2.0 on drafter_net & prefill_roofline
        for bound in (1.0, 2.0):
            r_dr = _base_valid_receipt()
            r_dr["anchor"] = False
            r_dr["metrics"]["c1"]["drafter_on_tok_s"] = 2.0
            r_dr["metrics"]["c1"]["drafter_off_tok_s"] = 20.0
            r_dr["metrics"]["roofline"]["waivers"] = [
                {
                    "check": "drafter_net",
                    "reason": "10x drafter regression must never be covered by any waiver",
                    "max_gap_ratio": bound,
                    "issued_utc": "2026-12-01T00:00:00Z",
                    "expires_utc": "2026-12-20T00:00:00Z",
                }
            ]
            res_dr = vr.validate_receipt_data(r_dr, now_utc=FIXED_NOW)
            self.assertFalse(res_dr["ok"])
            self.assertIn("drafter_net", res_dr["failing_gates"])

            r_pf = _base_valid_receipt()
            r_pf["anchor"] = False
            r_pf["metrics"]["context"]["32k"]["warm_cached_tokens"] = 0
            r_pf["metrics"]["roofline"]["waivers"] = [
                {
                    "check": "prefill_roofline",
                    "reason": "0% warm prefix cache hit has infinite gap_ratio",
                    "max_gap_ratio": bound,
                    "issued_utc": "2026-12-01T00:00:00Z",
                    "expires_utc": "2026-12-20T00:00:00Z",
                }
            ]
            res_pf = vr.validate_receipt_data(r_pf, now_utc=FIXED_NOW)
            self.assertFalse(res_pf["ok"])
            self.assertIn("prefill_roofline", res_pf["failing_gates"])

    def test_split_fingerprint_provenance_and_cli_check_fingerprints(self) -> None:
        """Split numerics/performance fingerprints validate provenance, soft-warn on Class E perf drift, and hard-fail on numerics drift."""
        from bench.run_bench import resolve_bench_fingerprints
        from tools.affected_benchmarks import compute_kernel_fingerprint

        # 1. Partial split stamp (numerics without performance) or non-hex -> hard fail in validate_receipt_data
        r_partial = _base_valid_receipt()
        r_partial["numerics_fingerprint"] = "abcdef0123456789"
        res_part = vr.validate_receipt_data(r_partial, now_utc=FIXED_NOW)
        self.assertFalse(res_part["ok"])
        self.assertTrue(
            any("numerics_fingerprint" in hf for hf in res_part["hard_fails"]),
            res_part["hard_fails"],
        )

        r_badhex = _base_valid_receipt()
        r_badhex["numerics_fingerprint"] = "not-hex-xyz!"
        r_badhex["performance_fingerprint"] = "abcdef0123456789"
        res_badhex = vr.validate_receipt_data(r_badhex, now_utc=FIXED_NOW)
        self.assertFalse(res_badhex["ok"])
        self.assertIn("provenance", res_badhex["failing_gates"])

        # 2. Valid split fingerprints pass validate_receipt_data
        r_good = _base_valid_receipt()
        r_good["numerics_fingerprint"] = "1111222233334444"
        r_good["performance_fingerprint"] = "5555666677778888"
        res_good = vr.validate_receipt_data(r_good, now_utc=FIXED_NOW)
        self.assertTrue(res_good["ok"], res_good["hard_fails"])

        # 3. CLI --check-fingerprints against temp repo:
        #    - numerics match + performance drift -> exit 2 (soft warn Class E)
        #    - numerics mismatch -> exit 1 (hard fail)
        #    - legacy stale receipt without split fields -> exit 1 (hard fail, zero silent skip!)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel, body in (
                ("proto/afd_protocol.h", "// proto\n"),
                ("metal/kernels/mxfp4_moe.metal", "// mxfp4\n"),
                ("tuning/defaults_mxfp4.json", '{"entries":[{"op":"gu","cfg":{"sg_per_tg":2,"rps":2,"k_unroll":1,"stage_x":0}}]}\n'),
                ("tuning/apple_m5_ultra_mxfp4.json", '{"entries":[{"op":"gu","cfg":{"sg_per_tg":2,"rps":2,"k_unroll":1,"stage_x":0}}]}\n'),
                ("tuning/sm_120_mxfp4.json", '{"entries":[{"op":"gu","cfg":{"sg_per_tg":2,"rps":2,"k_unroll":1,"stage_x":0}}]}\n'),
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

            cat = {
                "schema": "hybridafd.catalog.v1",
                "anchor_receipts": {
                    "mxfp4": [
                        "benchmarks/receipts/split_mxfp4.json",
                        "benchmarks/receipts/legacy_mxfp4.json",
                    ],
                },
                "kernel_deps": {
                    "shared_wire": ["proto/afd_protocol.h"],
                    "mxfp4": [
                        "metal/kernels/mxfp4_moe.metal",
                        "tuning/defaults_mxfp4.json",
                        "tuning/apple_m5_ultra_mxfp4.json",
                        "tuning/sm_120_mxfp4.json",
                    ],
                },
                "kernel_dep_roles": {
                    "numerics": ["proto/afd_protocol.h", "metal/kernels/mxfp4_moe.metal"],
                    "performance": [
                        "tuning/defaults_mxfp4.json",
                        "tuning/apple_m5_ultra_mxfp4.json",
                        "tuning/sm_120_mxfp4.json",
                    ],
                },
                "models": [
                    {"slug": "deepseek-v41-flash", "quant": "MXFP4", "quant_family": "mxfp4"},
                ],
            }
            (root / "models").mkdir(parents=True, exist_ok=True)
            (root / "models" / "catalog.json").write_text(json.dumps(cat), encoding="utf-8")

            fp0 = compute_kernel_fingerprint("mxfp4", chips=["apple_m5_ultra", "sm_120"], repo_root=root, catalog_data=cat)
            rec_dir = root / "benchmarks" / "receipts"
            rec_dir.mkdir(parents=True, exist_ok=True)

            rec_split = _base_valid_receipt()
            rec_split["timestamp_utc"] = "2026-12-06T00:00:00Z"
            rec_split["quant_family"] = "mxfp4"
            rec_split["kernel_fingerprint"] = fp0["short_fingerprint"]
            rec_split["numerics_fingerprint"] = fp0["short_numerics_fingerprint"]
            rec_split["performance_fingerprint"] = fp0["short_performance_fingerprint"]
            rec_split["topology"]["model"] = {"slug": "deepseek-v41-flash", "quant": "MXFP4", "quant_family": "mxfp4"}
            rec_split["topology"]["nodes"] = [
                {"id": "gpu0", "kind": "cuda", "device": "NVIDIA RTX PRO 6000 Blackwell"},
                {"id": "mac0", "kind": "metal", "device": "Apple M5 Ultra"},
            ]
            rec_split["metrics"]["memory"]["nodes"] = [
                {"node_id": "gpu0", "kind": "cuda", "used_gib": 28.0, "peak_gib": 29.0, "cap_gib": 96.0},
                {"node_id": "mac0", "kind": "metal", "used_gib": 140.0, "peak_gib": 142.0, "cap_gib": 256.0},
            ]
            p_split = rec_dir / "split_mxfp4.json"
            p_split.write_text(json.dumps(rec_split), encoding="utf-8")

            # Mutate ONLY tuning -> Class E performance_only_drift -> exit code 2 (soft warn)
            (root / "tuning" / "apple_m5_ultra_mxfp4.json").write_text(
                '{"entries":[{"op":"gu","cfg":{"sg_per_tg":4,"rps":2,"k_unroll":1,"stage_x":0}}]}\n',
                encoding="utf-8",
            )
            proc_perf = subprocess.run(
                [sys.executable, str(REPO_ROOT / "bench" / "validate_receipts.py"), "--check-fingerprints", "--json", str(p_split)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_perf.returncode, 2, proc_perf.stdout + proc_perf.stderr)
            out_perf = json.loads(proc_perf.stdout)
            self.assertTrue(out_perf["ok"])
            self.assertIn("kernel_fingerprint_perf_drift", out_perf["warnings_by_gate"])

            # Mutate .metal numerics -> numerics_drift -> exit code 1 (hard fail with explicit numerics_fingerprint gate!)
            (root / "metal" / "kernels" / "mxfp4_moe.metal").write_text("// mxfp4 v2\n", encoding="utf-8")
            proc_num = subprocess.run(
                [sys.executable, str(REPO_ROOT / "bench" / "validate_receipts.py"), "--check-fingerprints", "--json", str(p_split)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_num.returncode, 1, proc_num.stdout + proc_num.stderr)
            out_num = json.loads(proc_num.stdout)
            self.assertFalse(out_num["ok"])
            self.assertIn("numerics_fingerprint", out_num["failures_by_gate"])

            # Legacy receipt without split fields -> exit code 1 with kernel_fingerprint gate (no silent skip!)
            rec_leg = dict(rec_split)
            rec_leg.pop("numerics_fingerprint")
            rec_leg.pop("performance_fingerprint")
            p_leg = rec_dir / "legacy_mxfp4.json"
            p_leg.write_text(json.dumps(rec_leg), encoding="utf-8")
            proc_leg = subprocess.run(
                [sys.executable, str(REPO_ROOT / "bench" / "validate_receipts.py"), "--check-fingerprints", "--json", str(p_leg)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_leg.returncode, 1, proc_leg.stdout + proc_leg.stderr)
            out_leg = json.loads(proc_leg.stdout)
            self.assertIn("kernel_fingerprint", out_leg["failures_by_gate"])

            # P1-3: check_anchor_receipts_tier0 passes --check-fingerprints when allow_stale_receipts=False
            # and blocks directly on exit 2 for an un-reverified anchor with Class E performance_only_drift!
            from tools import preflight as preflight_mod
            (root / "metal" / "kernels" / "mxfp4_moe.metal").write_text("// mxfp4\n", encoding="utf-8")
            (root / "bench").mkdir(parents=True, exist_ok=True)
            (root / "cli").symlink_to(REPO_ROOT / "cli")
            (root / "packages").symlink_to(REPO_ROOT / "packages")
            (root / "tools").symlink_to(REPO_ROOT / "tools")
            (root / "bench" / "validate_receipts.py").write_text(
                (REPO_ROOT / "bench" / "validate_receipts.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            cat_single_anchor = dict(cat, anchor_receipts={"mxfp4": ["benchmarks/receipts/split_mxfp4.json"]})
            (root / "models" / "catalog.json").write_text(json.dumps(cat_single_anchor), encoding="utf-8")
            t0_blocked = preflight_mod.check_anchor_receipts_tier0(root, allow_stale_receipts=False)
            self.assertEqual(t0_blocked["status"], "fail", t0_blocked)
            self.assertEqual(t0_blocked["details"]["exit_code"], 2, t0_blocked)
            t0_waived = preflight_mod.check_anchor_receipts_tier0(root, allow_stale_receipts=True)
            self.assertEqual(t0_waived["status"], "pass", t0_waived)

            # §6.3 nit alignment: 1 fresh split anchor + 1 sibling kernel_fingerprint_perf_drift anchor in SAME
            # (quant, host_class) -> sibling clears cleanly to `warn`! Zero fresh anchors in that class -> `fail`!
            fp1 = compute_kernel_fingerprint("mxfp4", chips=["apple_m5_ultra", "sm_120"], repo_root=root, catalog_data=cat)
            rec_fresh_sibling = copy.deepcopy(rec_split)
            rec_fresh_sibling["id"] = "split-mxfp4-fresh-anchor"
            rec_fresh_sibling["kernel_fingerprint"] = fp1["short_fingerprint"]
            rec_fresh_sibling["numerics_fingerprint"] = fp1["short_numerics_fingerprint"]
            rec_fresh_sibling["performance_fingerprint"] = fp1["short_performance_fingerprint"]
            p_fresh = rec_dir / "split_mxfp4_fresh.json"
            p_fresh.write_text(json.dumps(rec_fresh_sibling), encoding="utf-8")

            cat_two_anchors = dict(
                cat,
                anchor_receipts={
                    "mxfp4": [
                        "benchmarks/receipts/split_mxfp4.json",
                        "benchmarks/receipts/split_mxfp4_fresh.json",
                    ]
                },
            )
            (root / "models" / "catalog.json").write_text(json.dumps(cat_two_anchors), encoding="utf-8")
            t0_cleared = preflight_mod.check_anchor_receipts_tier0(root, allow_stale_receipts=False)
            self.assertEqual(t0_cleared["status"], "warn", t0_cleared)
            self.assertEqual(len(t0_cleared["details"]["cleared_sibling_perf_drift_anchors"]), 1, t0_cleared)
            self.assertEqual(
                t0_cleared["details"]["cleared_sibling_perf_drift_anchors"][0]["path"],
                "benchmarks/receipts/split_mxfp4.json",
            )

            # Sibling with an ADDITIONAL non-perf Tier 0 warning (dram_efficiency_pct < 50%) MUST STILL FAIL!
            rec_extra_warn = copy.deepcopy(rec_split)
            rec_extra_warn["metrics"]["roofline"]["dram_efficiency_pct"] = 45.0
            p_split.write_text(json.dumps(rec_extra_warn), encoding="utf-8")
            t0_extra_warn = preflight_mod.check_anchor_receipts_tier0(root, allow_stale_receipts=False)
            self.assertEqual(t0_extra_warn["status"], "fail", t0_extra_warn)
            p_split.write_text(json.dumps(rec_split), encoding="utf-8")

            # Fresh anchor in a DIFFERENT host_class (apple_m5_max instead of apple_m5_ultra) MUST STILL FAIL!
            rec_diff_host = copy.deepcopy(rec_fresh_sibling)
            fp1_max = compute_kernel_fingerprint("mxfp4", chips=["apple_m5_max", "sm_120"], repo_root=root, catalog_data=cat)
            rec_diff_host["kernel_fingerprint"] = fp1_max["short_fingerprint"]
            rec_diff_host["numerics_fingerprint"] = fp1_max["short_numerics_fingerprint"]
            rec_diff_host["performance_fingerprint"] = fp1_max["short_performance_fingerprint"]
            rec_diff_host["topology"]["nodes"][1]["device"] = "Apple M5 Max"
            p_fresh.write_text(json.dumps(rec_diff_host), encoding="utf-8")
            t0_diff_host = preflight_mod.check_anchor_receipts_tier0(root, allow_stale_receipts=False)
            self.assertEqual(t0_diff_host["status"], "fail", t0_diff_host)

        # 4. P2-6: NON_WAIVABLE_CHECKS explicitly rejects waivers targeting kernel_fingerprint,
        #    numerics_fingerprint, and kernel_fingerprint_perf_drift (on both anchors and non-anchors)!
        for forbidden_chk in ("kernel_fingerprint", "numerics_fingerprint", "kernel_fingerprint_perf_drift"):
            self.assertIn(forbidden_chk, vr.NON_WAIVABLE_CHECKS)
            r_w = _base_valid_receipt()
            r_w["anchor"] = False
            r_w["metrics"]["roofline"]["waivers"] = [{
                "check": forbidden_chk,
                "reason": "Attempting to waive non-waivable fingerprint check.",
                "max_gap_ratio": 1.2,
                "issued_utc": "2026-12-01T00:00:00Z",
                "expires_utc": "2026-12-20T00:00:00Z",
            }]
            res_w = vr.validate_receipt_data(r_w, now_utc=FIXED_NOW)
            self.assertFalse(res_w["ok"])
            self.assertTrue(
                any(f"cannot waive non-waivable check '{forbidden_chk}'" in hf for hf in res_w["hard_fails"]),
                res_w["hard_fails"],
            )

        # 5. P1-2: Anti-restamp gate MUST catch adding/removing/modifying split stamps on legacy receipts
        #    even when kernel_fingerprint and metrics are completely untouched!
        from tools import pr_receipt_diff as pr_diff_mod
        legacy_base = _base_valid_receipt()
        legacy_base["kernel_fingerprint"] = "aaaa1111bbbb2222"
        legacy_base["metrics"]["c1"] = {"pooled_tok_s": 100.0, "code_tok_s": 110.0}

        # Exploit: add numerics_fingerprint & performance_fingerprint at top-level with identical metrics & kernel_fingerprint
        cand_add_top = copy.deepcopy(legacy_base)
        cand_add_top["numerics_fingerprint"] = "1111222233334444"
        cand_add_top["performance_fingerprint"] = "5555666677778888"
        viol_top = pr_diff_mod.check_fingerprint_restamp(cand_add_top, legacy_base)
        self.assertIsNotNone(viol_top, "Adding split fingerprints to legacy receipt MUST fail anti-restamp!")
        assert viol_top is not None
        self.assertIn("numerics_fingerprint", viol_top["changed_fields"])
        self.assertIn("performance_fingerprint", viol_top["changed_fields"])

        # Exploit variant: add split stamps only under provenance
        cand_add_prov = copy.deepcopy(legacy_base)
        cand_add_prov.setdefault("provenance", {})["numerics_fingerprint"] = "1111222233334444"
        cand_add_prov["provenance"]["performance_fingerprint"] = "5555666677778888"
        viol_prov = pr_diff_mod.check_fingerprint_restamp(cand_add_prov, legacy_base)
        self.assertIsNotNone(viol_prov, "Adding split fingerprints under provenance MUST fail anti-restamp!")

        # Removing split stamps without re-measuring also fails anti-restamp
        viol_rm = pr_diff_mod.check_fingerprint_restamp(legacy_base, cand_add_top)
        self.assertIsNotNone(viol_rm, "Removing split fingerprints without re-measuring MUST fail anti-restamp!")

        # 6. P2-7: bench/run_bench.py resolve_bench_fingerprints emits split fingerprints and fails closed
        #    when chips are missing for a quant with per-chip tuning tables or when catalog/quant is invalid!
        bfp = resolve_bench_fingerprints("deepseek-v41-flash", chips=["apple_m5_ultra", "sm_120"], repo_root=REPO_ROOT)
        self.assertIsNotNone(bfp)
        assert bfp is not None
        self.assertEqual(bfp["quant_family"], "mxfp4")
        self.assertEqual(len(bfp["kernel_fingerprint"]), 16)
        self.assertEqual(len(bfp["numerics_fingerprint"]), 16)
        self.assertEqual(len(bfp["performance_fingerprint"]), 16)

        with self.assertRaises(ValueError):
            resolve_bench_fingerprints("deepseek-v41-flash", chips=[], repo_root=REPO_ROOT)
        with self.assertRaises(ValueError):
            resolve_bench_fingerprints("deepseek-v41-flash", quant="invalid_quant_xyz", chips=["sm_120"], repo_root=REPO_ROOT)
        with tempfile.TemporaryDirectory() as empty_td:
            with self.assertRaises(FileNotFoundError):
                resolve_bench_fingerprints("deepseek-v41-flash", chips=["sm_120"], repo_root=Path(empty_td))
            self.assertIsNone(
                resolve_bench_fingerprints(
                    "deepseek-v41-flash",
                    chips=["sm_120"],
                    repo_root=Path(empty_td),
                    require_catalog=False,
                )
            )

    def test_tier1_and_tier4_fail_closed_enforcement(self) -> None:
        """Roofline utilization (decode/prefill) and external_ratio (< 0.50) fail closed."""
        r_ok = _base_valid_receipt()
        r_ok["metrics"]["roofline"]["decode_dram_util_pct"] = 62.5
        r_ok["metrics"]["roofline"]["prefill_32k_cublaslt_bf16_util_pct"] = 36.0
        r_ok["metrics"]["roofline"]["ours_over_vllm"] = {"cold_pf_8k": 0.85, "decode_short_undrafted_256": 1.05}
        res_ok = vr.validate_receipt_data(r_ok, is_anchor=True, now_utc=FIXED_NOW)
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])
        self.assertEqual(res_ok["exit_code"], 0)

        r_bad = _base_valid_receipt()
        r_bad["metrics"]["roofline"]["decode_dram_util_pct"] = 35.01
        r_bad["metrics"]["roofline"]["prefill_32k_cublaslt_bf16_util_pct"] = 4.56
        r_bad["metrics"]["roofline"]["ours_over_vllm"] = {"cold_pf_8k": 0.0942, "decode_short_undrafted_256": 0.5852}
        res_bad = vr.validate_receipt_data(r_bad, is_anchor=True, now_utc=FIXED_NOW)
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["exit_code"], 1)
        self.assertIn("decode_utilization", res_bad["failing_gates"])
        self.assertIn("prefill_utilization", res_bad["failing_gates"])
        self.assertIn("external_ratio", res_bad["failing_gates"])

    def test_gate5_slc_memcpy_clamped_to_physical_dram_bw(self) -> None:
        """SLC-resident memcpy_gbps > metal bw_gb_s clamps t_dram_floor to physical DRAM."""
        try:
            from bench import gate5_roofline as g5
        except ImportError:
            self.skipTest("bench/gate5_roofline.py is lab-only")

        rec = _base_valid_receipt()
        rec["topology"] = {
            "model": {"id": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4", "quant_family": "nvfp4"},
            "nodes": [
                {"id": "gpu0", "role": "coordinator", "kind": "cuda", "mem_total_gib": 32.0, "mem_limit_gib": 31.8},
                {"id": "m5u", "role": "worker", "kind": "metal", "device": "Apple M5 Ultra", "bw_gb_s": 1228.0},
            ],
            "links": [{"from": "gpu0", "to": "m5u", "rtt_us": 245.0, "link_gbps": 10.0}],
            "placement": {"local_layers": 21},
        }
        # 68.12 MB fits in M5 Ultra's 192 MB SLC -> memcpy_gbps=2037 GB/s (29.73 us),
        # while physical DRAM floor is 68124672 / (1228 * 1e3) = 55.48 us -> 64.88% DRAM eff.
        rec["metrics"]["roofline"]["empirical_floors"] = {
            "chip_slug": "apple_m5_ultra",
            "model_id": "nemotron3_super",
            "quant_family": "nvfp4",
            "batch_points": [
                {
                    "batch": 1,
                    "active_bytes": 68124672,
                    "t_mem_copy_us": 29.7277,
                    "t_relaxed_us": 85.5002,
                    "t_exact_us": 85.5002,
                    "memcpy_gbps": 2036.9986,
                    "achieved_gbps": 796.7781,
                    "exact_bf16_pct": 100.0,
                }
            ],
        }
        out = g5.evaluate_gate5(rec, is_anchor=True, now_utc=FIXED_NOW)
        self.assertAlmostEqual(out["roofline"]["dram_efficiency_pct"], 64.88, places=1)
        self.assertNotIn("dram_efficiency_pct", [w["check"] for w in out["soft_warns"]])

        # Unclamped path: when memcpy_gbps <= 1.05 * bw_gb_s (true DRAM-resident transfer),
        # raw t_mem_copy_us is preserved untouched (e.g. 92.51 / 143.71 = 64.37%, not active_bytes/bw).
        rec_unclamped = copy.deepcopy(rec)
        rec_unclamped["metrics"]["roofline"]["empirical_floors"]["batch_points"] = [
            {
                "batch": 1,
                "active_bytes": 127401984,
                "t_mem_copy_us": 92.5104,
                "t_relaxed_us": 143.7083,
                "t_exact_us": 143.7083,
                "memcpy_gbps": 1224.1455,
                "achieved_gbps": 886.5318,
                "exact_bf16_pct": 100.0,
            }
        ]
        out_u = g5.evaluate_gate5(rec_unclamped, is_anchor=True, now_utc=FIXED_NOW)
        self.assertAlmostEqual(out_u["roofline"]["dram_efficiency_pct"], 64.37, places=2)

    def test_embedded_afd_stats_cross_checks_fail_closed(self) -> None:
        """Embedded /afd_stats must not contradict memory cap or zero-overflow guards."""
        # 1. Clean embedded afd_stats passes
        r_ok = _base_valid_receipt()
        r_ok["metrics"]["breakdown"]["afd_stats"] = {
            "gpu_vram_peak_bytes": int(30.5 * (1024 ** 3)),
            "mac_reserve_overflows": 0,
            "mac_max_mid_pass_growth": 0,
        }
        res_ok = vr.validate_receipt_data(r_ok, now_utc=FIXED_NOW)
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])

        # 2. Live gpu_vram_peak_bytes > simulated cap_gib -> HARD FAIL
        r_vram = copy.deepcopy(r_ok)
        r_vram["metrics"]["breakdown"]["afd_stats"]["gpu_vram_peak_bytes"] = int(33.16 * (1024 ** 3))
        res_vram = vr.validate_receipt_data(r_vram, now_utc=FIXED_NOW)
        self.assertFalse(res_vram["ok"])
        self.assertIn("embedded_afd_stats", res_vram["failing_gates"])

        # 3. Live mac_reserve_overflows > 0 -> HARD FAIL
        r_ovf = copy.deepcopy(r_ok)
        r_ovf["metrics"]["breakdown"]["afd_stats"]["mac_reserve_overflows"] = 2
        res_ovf = vr.validate_receipt_data(r_ovf, now_utc=FIXED_NOW)
        self.assertFalse(res_ovf["ok"])
        self.assertIn("embedded_afd_stats", res_ovf["failing_gates"])

        # 4. Live mac_max_mid_pass_growth > 0 -> HARD FAIL
        r_gr = copy.deepcopy(r_ok)
        r_gr["metrics"]["breakdown"]["afd_stats"]["mac_max_mid_pass_growth"] = 524288
        res_gr = vr.validate_receipt_data(r_gr, now_utc=FIXED_NOW)
        self.assertFalse(res_gr["ok"])
        self.assertIn("embedded_afd_stats", res_gr["failing_gates"])

        # 5. String/null/negative gpu_vram_peak_bytes -> HARD FAIL (fail-closed)
        for bad_vram in ("33160000000", None, -1, True):
            r_bad_v = copy.deepcopy(r_ok)
            r_bad_v["metrics"]["breakdown"]["afd_stats"]["gpu_vram_peak_bytes"] = bad_vram
            res_bv = vr.validate_receipt_data(r_bad_v, now_utc=FIXED_NOW)
            self.assertFalse(res_bv["ok"], f"Expected hard fail for gpu_vram_peak_bytes={bad_vram!r}")
            self.assertIn("embedded_afd_stats", res_bv["failing_gates"])

        # 6. Explicit null/bool mac_reserve_overflows -> HARD FAIL
        for bad_ovf in (None, "0", True):
            r_bad_o = copy.deepcopy(r_ok)
            r_bad_o["metrics"]["breakdown"]["afd_stats"]["mac_reserve_overflows"] = bad_ovf
            res_bo = vr.validate_receipt_data(r_bad_o, now_utc=FIXED_NOW)
            self.assertFalse(res_bo["ok"], f"Expected hard fail for mac_reserve_overflows={bad_ovf!r}")
            self.assertIn("embedded_afd_stats", res_bo["failing_gates"])

        # 7. metrics.afd_stats_c1 violation -> HARD FAIL
        r_c1 = copy.deepcopy(r_ok)
        r_c1["metrics"]["afd_stats_c1"] = {"mac_reserve_overflows": 1, "mac_max_mid_pass_growth": 0}
        res_c1 = vr.validate_receipt_data(r_c1, now_utc=FIXED_NOW)
        self.assertFalse(res_c1["ok"])
        self.assertIn("embedded_afd_stats", res_c1["failing_gates"])

        # 8. Embedded local_layers mismatch vs declared config.local_layers -> HARD FAIL
        r_ll = copy.deepcopy(r_ok)
        r_ll["config"]["local_layers"] = 20
        r_ll["metrics"]["breakdown"]["afd_stats"]["local_layers"] = 99
        res_ll = vr.validate_receipt_data(r_ll, now_utc=FIXED_NOW)
        self.assertFalse(res_ll["ok"])
        self.assertIn("embedded_afd_stats", res_ll["failing_gates"])

        # 9. Embedded remote_layers mismatch vs topology.placement.layers -> HARD FAIL
        r_rl = copy.deepcopy(r_ok)
        r_rl["topology"]["placement"] = {
            "local_layers": 20,
            "layers": [{"layer": i, "local_complete": i < 20} for i in range(40)],
        }
        r_rl["metrics"]["breakdown"]["afd_stats"]["remote_layers"] = 15
        res_rl = vr.validate_receipt_data(r_rl, now_utc=FIXED_NOW)
        self.assertFalse(res_rl["ok"])
        self.assertIn("embedded_afd_stats", res_rl["failing_gates"])

        # 10. Hybrid Mamba+MoE backbone (e.g. Nemotron 88L / 40 MoE): afd_stats.local_layers = moe_layers - remote_layers passes
        r_nem = copy.deepcopy(r_ok)
        r_nem["config"]["local_layers"] = 21
        r_nem["topology"].setdefault("model", {})["layers"] = 88
        r_nem["topology"]["model"]["features"] = {"moe_layers": 40}
        r_nem["topology"]["placement"] = {
            "local_layers": 21,
            "layers": [{"layer": i, "local_complete": i < 57} for i in range(88)],  # 31 remote MoE -> 9 local MoE
        }
        r_nem["metrics"]["breakdown"]["afd_stats"]["local_layers"] = 9
        r_nem["metrics"]["breakdown"]["afd_stats"]["remote_layers"] = 31
        res_nem = vr.validate_receipt_data(r_nem, now_utc=FIXED_NOW)
        self.assertTrue(res_nem["ok"], res_nem["hard_fails"])

    def test_standalone_roofline_crosscheck_rejects_stale_prefill_and_dram_eff(self) -> None:
        sb = _base_valid_standalone()
        sb["metrics"]["context"]["32k"]["cold_prefill_tok_s"] = 2223.66
        live_pf32 = 2223.66
        live_off = float(sb["metrics"]["c1"]["undrafted_pooled_tok_s"])
        sb["metrics"]["roofline"]["dram_bound_decode_tok_s"] = 100.0
        sb["metrics"]["roofline"]["dram_efficiency_pct"] = round(live_off, 2)
        sb["metrics"]["roofline"]["prefill_32k_cold_tok_s"] = round(live_pf32, 2)
        res_ok = vr.validate_receipt_data(sb, now_utc=FIXED_NOW)
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])

        sb_stale_pf = copy.deepcopy(sb)
        sb_stale_pf["metrics"]["roofline"]["prefill_32k_cold_tok_s"] = round(live_pf32 * 4.0, 2)
        res_pf = vr.validate_receipt_data(sb_stale_pf, now_utc=FIXED_NOW)
        self.assertFalse(res_pf["ok"])
        self.assertIn("gate5_roofline", res_pf["failing_gates"])

        sb_stale_dram = copy.deepcopy(sb)
        sb_stale_dram["metrics"]["roofline"]["dram_efficiency_pct"] = round(live_off + 15.0, 2)
        res_dram = vr.validate_receipt_data(sb_stale_dram, now_utc=FIXED_NOW)
        self.assertFalse(res_dram["ok"])
        self.assertIn("gate5_roofline", res_dram["failing_gates"])

    def test_telemetry_v2_and_concurrency_stats_validation(self) -> None:
        rec = _base_valid_receipt()
        rec["metrics"]["breakdown"]["afd_stats"] = {
            "telemetry_version": 2,
            "schedule_family": "staggered_2mb_cabi",
            "us_coord_shared_expert": 12000,
            "us_recv_blocked": 45000,
            "window_calls": 10,
            "window_rows": 50,
        }
        rec["metrics"]["concurrency_stats"] = {
            "c1": {"telemetry_version": 2, "schedule_family": "staggered_2mb_cabi", "window_calls": 10},
            "c4": {"telemetry_version": 2, "schedule_family": "staggered_2mb_cabi", "window_calls": 20},
        }
        res_ok = vr.validate_receipt_data(rec, now_utc=FIXED_NOW)
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])

        # telemetry_version >= 2 without valid schedule_family fails closed
        rec_bad_sf = copy.deepcopy(rec)
        rec_bad_sf["metrics"]["breakdown"]["afd_stats"]["schedule_family"] = "unknown_sched"
        res_bad_sf = vr.validate_receipt_data(rec_bad_sf, now_utc=FIXED_NOW)
        self.assertFalse(res_bad_sf["ok"])
        self.assertIn("telemetry_v2", res_bad_sf["failing_gates"])

        # Bad concurrency_stats key or negative timer fails closed
        rec_bad_cs = copy.deepcopy(rec)
        rec_bad_cs["metrics"]["concurrency_stats"]["c4"]["us_recv_blocked"] = -5
        res_bad_cs = vr.validate_receipt_data(rec_bad_cs, now_utc=FIXED_NOW)
        self.assertFalse(res_bad_cs["ok"])
        self.assertIn("telemetry_v2", res_bad_cs["failing_gates"])

        # Empty concurrency_stats, non-bool is_decode_delta, negative decode_rpc_calls & nested row_buckets fail closed
        rec_empty_cs = copy.deepcopy(rec)
        rec_empty_cs["metrics"]["concurrency_stats"] = {}
        self.assertIn("telemetry_v2", vr.validate_receipt_data(rec_empty_cs, now_utc=FIXED_NOW)["failing_gates"])

        rec_bad_flag = copy.deepcopy(rec)
        rec_bad_flag["metrics"]["concurrency_stats"]["c1"]["is_decode_delta"] = "yes"
        self.assertIn("telemetry_v2", vr.validate_receipt_data(rec_bad_flag, now_utc=FIXED_NOW)["failing_gates"])

        rec_bad_bucket = copy.deepcopy(rec)
        rec_bad_bucket["metrics"]["concurrency_stats"]["c4"]["decode_rpc_calls"] = -1
        rec_bad_bucket["metrics"]["concurrency_stats"]["c4"]["row_buckets"] = {
            "b1": {"calls": 2, "net_us": -3.0, "mac_gpu_us": 1.0, "mac_wall_us": 2.0}
        }
        res_bad_b = vr.validate_receipt_data(rec_bad_bucket, now_utc=FIXED_NOW)
        self.assertFalse(res_bad_b["ok"])
        self.assertTrue(any("decode_rpc_calls" in f for f in res_bad_b["hard_fails"]))
        self.assertTrue(any("row_buckets.b1.net_us" in f for f in res_bad_b["hard_fails"]))

    def test_standalone_remote_quant_requires_cuda_and_valid_strict_subset_mask(self) -> None:
        from cli.receipt_evidence import loads as load_receipt_json

        base_gpu = load_receipt_json(
            (Path(__file__).resolve().parents[1] / "benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json").read_text(encoding="utf-8")
        )
        base_gpu["quant_family"] = "bf16"
        base_gpu["model"]["slug"] = "qwen4-35b-bf16"
        base_gpu["model"]["quant_family"] = "bf16"
        base_gpu["model"]["remote_quant_family"] = "fp8"
        base_gpu["model"]["local_layer_mask"] = "0xff"
        base_gpu["provenance"]["quant_family"] = "bf16"
        base_gpu["provenance"]["remote_quant_family"] = "fp8"

        # Valid standalone CUDA BF16+FP8 sandwich passes provenance remote_quant check (catalog resolves 40 layers)
        res_ok = vr.validate_receipt_data(base_gpu, mode="standalone", now_utc=FIXED_NOW)
        self.assertFalse(any("standalone runs cannot have a different remote_quant_family" in f for f in res_ok["hard_fails"]), res_ok["hard_fails"])

        # Missing mask, full mask (0xffffffffff), empty mask (0x0), and garbage mask all fail closed
        for bad_mask in (None, "", "0x0", "0xffffffffff", "garbage"):
            bad = copy.deepcopy(base_gpu)
            if bad_mask is None:
                bad["model"].pop("local_layer_mask", None)
            else:
                bad["model"]["local_layer_mask"] = bad_mask
            res_bad = vr.validate_receipt_data(bad, mode="standalone", now_utc=FIXED_NOW)
            self.assertTrue(
                any("standalone runs cannot have a different remote_quant_family" in f for f in res_bad["hard_fails"]),
                f"expected fail for mask={bad_mask!r}, got {res_bad['hard_fails']}",
            )

        # Forged self-asserted layer count disagreeing with catalog (e.g. model.layers=100 + full 40-layer mask) fails closed
        forged = copy.deepcopy(base_gpu)
        forged["model"]["layers"] = 100
        forged["model"]["local_layer_mask"] = "0xffffffffff"
        res_forged = vr.validate_receipt_data(forged, mode="standalone", now_utc=FIXED_NOW)
        self.assertTrue(
            any("standalone runs cannot have a different remote_quant_family" in f for f in res_forged["hard_fails"]),
            res_forged["hard_fails"],
        )

        # Standalone Mac rig MUST fail closed even if a spoofed config.execution_topology="standalone_cuda" is injected
        base_mac = load_receipt_json(
            (Path(__file__).resolve().parents[1] / "benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json").read_text(encoding="utf-8")
        )
        base_mac["model"]["remote_quant_family"] = "fp8"
        base_mac["model"]["local_layer_mask"] = "0xff"
        base_mac["provenance"]["remote_quant_family"] = "fp8"
        base_mac["config"] = {"execution_topology": "standalone_cuda", "local_layer_mask": "0xff", "total_layers": 40}
        res_mac = vr.validate_receipt_data(base_mac, mode="standalone", now_utc=FIXED_NOW)
        self.assertTrue(
            any("standalone runs cannot have a different remote_quant_family" in f for f in res_mac["hard_fails"]),
            res_mac["hard_fails"],
        )

    def test_optional_metrics_fidelity_validation_and_scrub(self) -> None:
        # 1. Valid full KL + Stage 2 fidelity passes cleanly (sibling to metrics.parity)
        rec = _base_valid_receipt()
        rec["metrics"]["fidelity"] = {
            "kl": {
                "mean_kl": 0.0164,
                "delta_pct": -20.4,
                "top1_agreement_pct": 95.37,
                "reference_label": "100% BF16 Hybrid (K=32)",
                "vocab_size": 248000,
                "tokens_evaluated": 4096,
                "method": "248K FP64 full-vocab KL",
            },
            "stage2": {
                "thinking_mode": "off",
                "reference_label": "100% BF16 Hybrid (K=32)",
                "min_holm_p": 1.0,
                "benchmarks": {
                    "ifeval": {"passed": 425, "n": 541, "pct": 78.56, "delta_vs_ref_pp": -0.74, "mcnemar_p": 1.0, "holm_p": 1.0},
                    "gsm8k": {"passed": 233, "n": 250, "pct": 93.20, "delta_vs_ref_pp": 0.80, "mcnemar_p": 1.0, "holm_p": 1.0},
                    "humaneval_plus": {"passed": 146, "n": 164, "pct": 89.02, "delta_vs_ref_pp": -1.22, "mcnemar_p": 1.0, "holm_p": 1.0},
                    "mbpp_plus": {"passed": 285, "n": 378, "pct": 75.40, "delta_vs_ref_pp": -1.32, "mcnemar_p": 1.0, "holm_p": 1.0},
                },
            },
        }
        res_ok = vr.validate_receipt_data(rec, now_utc=FIXED_NOW)
        self.assertTrue(res_ok["ok"], res_ok["hard_fails"])

        # 2. KL-only and BF16-reference (null delta/mcnemar_p) modes pass cleanly
        rec_kl_only = copy.deepcopy(rec)
        del rec_kl_only["metrics"]["fidelity"]["stage2"]
        self.assertTrue(vr.validate_receipt_data(rec_kl_only, now_utc=FIXED_NOW)["ok"])

        rec_ref = copy.deepcopy(rec)
        rec_ref["metrics"]["fidelity"]["kl"]["mean_kl"] = 0.0
        rec_ref["metrics"]["fidelity"]["kl"]["delta_pct"] = None
        rec_ref["metrics"]["fidelity"]["kl"]["is_reference"] = True
        for b in rec_ref["metrics"]["fidelity"]["stage2"]["benchmarks"].values():
            b["delta_vs_ref_pp"] = None
            b["mcnemar_p"] = None
            b["holm_p"] = None
        rec_ref["metrics"]["fidelity"]["stage2"]["min_holm_p"] = None
        self.assertTrue(vr.validate_receipt_data(rec_ref, now_utc=FIXED_NOW)["ok"])

        # 2b. Reference arm with non-zero KL or non-zero delta_pct fails closed
        rec_bad_ref = copy.deepcopy(rec_ref)
        rec_bad_ref["metrics"]["fidelity"]["kl"]["mean_kl"] = 0.01
        self.assertIn("fidelity", vr.validate_receipt_data(rec_bad_ref, now_utc=FIXED_NOW)["failing_gates"])

        # 3. Unknown keys inside metrics.fidelity fail closed (and never trigger _scan_parity)
        rec_unknown = copy.deepcopy(rec)
        rec_unknown["metrics"]["fidelity"]["exact_match_note"] = False
        res_unk = vr.validate_receipt_data(rec_unknown, now_utc=FIXED_NOW)
        self.assertIn("fidelity", res_unk["failing_gates"])
        self.assertNotIn("parity", res_unk["failing_gates"])

        # 3b. Statistical consistency checks (min_holm_p, holm_p >= mcnemar_p, delta_vs_ref_pp, Wilson CI, ci_low..ci_high, verdict)
        r_mhp = copy.deepcopy(rec)
        r_mhp["metrics"]["fidelity"]["stage2"]["min_holm_p"] = 1.0
        r_mhp["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["holm_p"] = 0.001
        self.assertIn("fidelity", vr.validate_receipt_data(r_mhp, now_utc=FIXED_NOW)["failing_gates"])

        # B3 regression: min_holm_p declared while rows only carry raw mcnemar_p (no holm_p) fails closed
        r_raw_mhp = copy.deepcopy(rec)
        r_raw_mhp["metrics"]["fidelity"]["stage2"]["min_holm_p"] = 0.8
        for b in r_raw_mhp["metrics"]["fidelity"]["stage2"]["benchmarks"].values():
            b.pop("holm_p", None)
        r_raw_mhp["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["mcnemar_p"] = 0.01
        self.assertIn("fidelity", vr.validate_receipt_data(r_raw_mhp, now_utc=FIXED_NOW)["failing_gates"])

        r_hm_lt_mc = copy.deepcopy(rec)
        r_hm_lt_mc["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["mcnemar_p"] = 0.5
        r_hm_lt_mc["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["holm_p"] = 0.2
        r_hm_lt_mc["metrics"]["fidelity"]["stage2"]["min_holm_p"] = 0.2
        self.assertIn("fidelity", vr.validate_receipt_data(r_hm_lt_mc, now_utc=FIXED_NOW)["failing_gates"])

        r_dv_ref = copy.deepcopy(rec)
        r_dv_ref["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["ref_pct"] = 90.0
        r_dv_ref["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["delta_vs_ref_pp"] = 0.80
        self.assertIn("fidelity", vr.validate_receipt_data(r_dv_ref, now_utc=FIXED_NOW)["failing_gates"])

        r_bad_ci = copy.deepcopy(rec)
        r_bad_ci["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["ci95_half_pp"] = 0.01
        self.assertIn("fidelity", vr.validate_receipt_data(r_bad_ci, now_utc=FIXED_NOW)["failing_gates"])

        r_bad_bounds = copy.deepcopy(rec)
        r_bad_bounds["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["ci_low"] = 95.0
        r_bad_bounds["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["ci_high"] = 99.0
        self.assertIn("fidelity", vr.validate_receipt_data(r_bad_bounds, now_utc=FIXED_NOW)["failing_gates"])

        # 3c. Dict-key scrub catches disallowed terms in benchmark keys and _knapsack_ / third-party refs
        r_key_knap = copy.deepcopy(rec)
        r_key_knap["metrics"]["fidelity"]["stage2"]["benchmarks"]["knapsack_suite"] = (
            r_key_knap["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]
        )
        self.assertIn("fidelity", vr.validate_receipt_data(r_key_knap, now_utc=FIXED_NOW)["failing_gates"])

        r_ext = copy.deepcopy(rec)
        r_ext["metrics"]["fidelity"]["kl"]["method"] = "tes" + "sera kl"
        self.assertIn("fidelity", vr.validate_receipt_data(r_ext, now_utc=FIXED_NOW)["failing_gates"])

        # 4. Negative or non-finite mean_kl rejected
        for bad_kl in (-0.001, float("nan"), float("inf"), True, "0.01"):
            r_bad = copy.deepcopy(rec)
            r_bad["metrics"]["fidelity"]["kl"]["mean_kl"] = bad_kl
            res = vr.validate_receipt_data(r_bad, now_utc=FIXED_NOW)
            self.assertFalse(res["ok"], f"expected fail for mean_kl={bad_kl!r}")
            self.assertIn("fidelity", res["failing_gates"])

        # 5. Invalid stage2 thinking_mode rejected
        for bad_tm in ("budget:1024", "auto", True, None):
            r_bad = copy.deepcopy(rec)
            r_bad["metrics"]["fidelity"]["stage2"]["thinking_mode"] = bad_tm
            res = vr.validate_receipt_data(r_bad, now_utc=FIXED_NOW)
            self.assertFalse(res["ok"], f"expected fail for thinking_mode={bad_tm!r}")
            self.assertIn("fidelity", res["failing_gates"])

        # 6. Bounds & exact pct consistency (abs(pct - 100*passed/n) <= 0.15) enforced
        r_over = copy.deepcopy(rec)
        r_over["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["passed"] = 251
        self.assertIn("fidelity", vr.validate_receipt_data(r_over, now_utc=FIXED_NOW)["failing_gates"])

        r_neg = copy.deepcopy(rec)
        r_neg["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["passed"] = -1
        self.assertIn("fidelity", vr.validate_receipt_data(r_neg, now_utc=FIXED_NOW)["failing_gates"])

        r_pct_drift = copy.deepcopy(rec)
        r_pct_drift["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["pct"] = 93.40
        self.assertIn("fidelity", vr.validate_receipt_data(r_pct_drift, now_utc=FIXED_NOW)["failing_gates"])

        r_bad_p = copy.deepcopy(rec)
        r_bad_p["metrics"]["fidelity"]["stage2"]["benchmarks"]["gsm8k"]["mcnemar_p"] = 1.2
        self.assertIn("fidelity", vr.validate_receipt_data(r_bad_p, now_utc=FIXED_NOW)["failing_gates"])

        # 7. Privacy & disallowed copy scrub on metrics.fidelity string fields
        r_priv = copy.deepcopy(rec)
        r_priv["metrics"]["fidelity"]["kl"]["reference_label"] = "host at /Users/dev/ref"
        res_priv = vr.validate_receipt_data(r_priv, now_utc=FIXED_NOW)
        self.assertFalse(res_priv["ok"])
        self.assertIn("privacy_hygiene", res_priv["failing_gates"])

        r_knap = copy.deepcopy(rec)
        r_knap["metrics"]["fidelity"]["kl"]["reference_label"] = "BF16+FP8 Knapsack K=20"
        res_knap = vr.validate_receipt_data(r_knap, now_utc=FIXED_NOW)
        self.assertFalse(res_knap["ok"])
        self.assertIn("fidelity", res_knap["failing_gates"])


if __name__ == "__main__":
    unittest.main()
