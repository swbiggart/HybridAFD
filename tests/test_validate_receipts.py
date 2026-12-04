# SPDX-License-Identifier: Apache-2.0
"""Unit tests for public CI receipt validator (bench/validate_receipts.py)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bench"))

import validate_receipts as vr  # noqa: E402


def _base_valid_receipt() -> dict:
    return {
        "schema": "hybridafd.benchmark.v1",
        "id": "synthetic-test-receipt-20261201",
        "rig": {"id": "test-rig", "name": "Test Rig", "simulated": False},
        "topology": {
            "nodes": [
                {
                    "id": "gpu0",
                    "kind": "cuda",
                    "role": "coordinator",
                    "gpus": 1,
                    "simulated": {"cap_gib": 31.8, "per_gpu_cap_gib": 31.8},
                },
                {"id": "mac0", "kind": "metal", "role": "worker"},
            ]
        },
        "config": {"pingpong": True},
        "metrics": {
            "c1": {
                "pooled_tok_s": 85.0,
                "exact_vs_undrafted": True,
                "prompts": {"p1": {"exact_vs_undrafted": True}},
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
                    "exact_cold_warm_parity": True,
                },
                "32k": {
                    "prompt_tokens": 46450,
                    "cold_ttft_s": 5.20,
                    "warm_ttft_s": 0.18,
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
                "empirical_floors": {"dvfs_droop_ratio": 1.02, "wire_coalescing_ratio": 1.1},
                "pathologies": {},
                "waivers": [],
            },
        },
    }


class TestValidateReceipts(unittest.TestCase):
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
            {"label": "8K (K=6)", "prompt_tokens": 8192, "cold_ttft_s": 2.0, "warm_ttft_s": 0.2, "exact_cold_warm_parity": True},
            {"label": "32K (K=6)", "prompt_tokens": 32768, "cold_ttft_s": 10.0, "warm_ttft_s": 6.0, "exact_cold_warm_parity": True},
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

    def test_all_exported_catalog_receipts_pass(self) -> None:
        cat = json.loads((REPO_ROOT / "models" / "catalog.json").read_text(encoding="utf-8"))
        active_receipts: list[Path] = []
        for m in cat["models"]:
            if m.get("lab_only") or str(m.get("public_release", "0.1.0")) != "0.1.0":
                continue
            for p in m.get("measured_receipts") or []:
                rp = REPO_ROOT / p
                self.assertTrue(rp.is_file(), f"catalog receipt missing on disk: {p}")
                active_receipts.append(rp)
        self.assertTrue(len(active_receipts) >= 1)
        for rp in sorted(set(active_receipts)):
            raw = rp.read_text(encoding="utf-8")
            data = json.loads(raw, parse_constant=vr._reject_json_constant)
            res = vr.validate_receipt_data(data, raw_text=raw, name=rp.name)
            self.assertTrue(res["ok"], f"{rp.name} failed: {res['hard_fails']}")


if __name__ == "__main__":
    unittest.main()
