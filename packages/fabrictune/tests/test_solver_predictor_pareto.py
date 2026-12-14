# SPDX-License-Identifier: Apache-2.0
"""Tests for Layer 3 generic solver, predictor, and toy SimpleGpuOffloadAdapter."""
from __future__ import annotations

import unittest
from typing import Any
from collections.abc import Mapping, Sequence

from fabrictune.predictor import TIER_BAND_FLOORS_PCT, predict_benchmark
from fabrictune.protocols import TopologyAdapter
from fabrictune.schemas import validate_placement_plan, validate_predicted_benchmark
from fabrictune.solver import filter_sibling_quality_tiers, select_best_sibling_quant, solve_placement


class SimpleGpuOffloadAdapter:
    """Toy Adapter #2 (`-ngl` single-GPU layer offload) proving zero engine-specific leakage
    across both `fabrictune.placement_plan.v1` and `fabrictune.predicted_benchmark.v1`.
    """

    name = "simple_gpu_offload"

    def enumerate(
        self,
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        constraints: Mapping[str, Any],
    ) -> Sequence[dict[str, Any]]:
        n_layers = int(graph["num_layers"])
        return [{"ngl": ngl} for ngl in range(0, n_layers + 1)]

    def is_feasible(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        constraints: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        ngl = int(candidate["ngl"])
        layer_gib = float(graph["layer_gib"])
        kv_gib = float(constraints.get("kv_gib", 2.0))
        gpu = cluster["nodes"][0]
        cpu = cluster["nodes"][1]
        gpu_need = ngl * layer_gib + kv_gib
        cpu_need = (int(graph["num_layers"]) - ngl) * layer_gib + 1.0
        if gpu_need > float(gpu["host"]["vram_gib"]):
            return False, "gpu_vram_exceeded"
        if cpu_need > float(cpu["host"]["ram_gib"]):
            return False, "cpu_ram_exceeded"
        return True, None

    def evaluate(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        tuning_digests: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ngl = int(candidate["ngl"])
        n_layers = int(graph["num_layers"])
        layer_gib = float(graph["layer_gib"])
        gpu_bw = float(cluster["nodes"][0]["ceilings"]["dram_floor_GB_s"])
        cpu_bw = float(cluster["nodes"][1]["ceilings"]["dram_floor_GB_s"])

        gpu_bytes = ngl * layer_gib * (1024.0 ** 3)
        cpu_bytes = (n_layers - ngl) * layer_gib * (1024.0 ** 3)
        step_s = (gpu_bytes / (gpu_bw * 1e9)) + (cpu_bytes / (cpu_bw * 1e9)) + 0.001
        c1_base = 1.0 / step_s
        return {
            "decode_c1_base_tok_s": c1_base,
            "decode_c1_speculative_tok_s": None,
            "decode_batch_tok_s": {"2": c1_base * 1.7, "4": c1_base * 2.8},
            "prefill_tok_s": c1_base * 14.0,
            "max_slots": 4,
            "max_context_tokens": 32768,
            "node_memory_gib": {
                "gpu0": {"device_peak_gib": ngl * layer_gib + 2.0, "host_rss_gib": 1.5},
                "cpu0": {"device_peak_gib": 0.0, "host_rss_gib": (n_layers - ngl) * layer_gib + 1.0},
            },
        }

    def tie_break_key(self, candidate: Mapping[str, Any], metrics: Mapping[str, Any]) -> tuple[Any, ...]:
        return (-int(candidate["ngl"]),)

    def to_assignments(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        graph: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        ngl = int(candidate["ngl"])
        n_layers = int(graph["num_layers"])
        out: list[dict[str, Any]] = []
        if ngl > 0:
            out.append({"node": "gpu0", "layers": f"0-{ngl - 1}", "shard": {"axis": "offload", "rank": 0, "world": 1}})
        if ngl < n_layers:
            out.append({"node": "cpu0", "layers": f"{ngl}-{n_layers - 1}", "shard": {"axis": "offload", "rank": 0, "world": 1}})
        return out

    def to_adapter_config(self, candidate: Mapping[str, Any], metrics: Mapping[str, Any]) -> dict[str, Any]:
        return {"n_gpu_layers": int(candidate["ngl"])}

    def emit_cli(self, plan: Mapping[str, Any]) -> list[str]:
        ngl = plan["adapter_config"]["n_gpu_layers"]
        return [f"llama-server -ngl {ngl}"]


class TestSolverPredictorPareto(unittest.TestCase):
    def _sample_cluster_and_graph(self) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        cluster = {
            "nodes": [
                {
                    "id": "gpu0",
                    "role": "accelerator",
                    "sku_id": "nvidia_rtx_pro_6000_maxq",
                    "ceilings": {"dram_floor_GB_s": 1638.0, "fp16_tflops": 437.0},
                    "host": {"vram_gib": 24.0},
                },
                {
                    "id": "cpu0",
                    "role": "host_cpu",
                    "sku_id": "generic_ddr5_host",
                    "ceilings": {"dram_floor_GB_s": 90.0, "fp16_tflops": 4.0},
                    "host": {"ram_gib": 64.0},
                },
            ]
        }
        fabric = [{"src": "gpu0", "dst": "cpu0", "link_class": "pcie", "bw_bidir_GB_s": 25.0, "rtt_p50_us": 5.0}]
        graph = {"repo_id": "org/toy-32l", "num_layers": 32, "layer_gib": 1.0}
        return cluster, fabric, graph

    def test_toy_adapter_satisfies_protocol_and_emits_valid_v1_schemas(self) -> None:
        adapter = SimpleGpuOffloadAdapter()
        self.assertIsInstance(adapter, TopologyAdapter)
        cluster, fabric, graph = self._sample_cluster_and_graph()

        plan = solve_placement(cluster, fabric, graph, adapter, goal="balanced")
        self.assertEqual(validate_placement_plan(plan), [])
        self.assertEqual(plan["adapter"], "simple_gpu_offload")
        # 24 GiB VRAM - 2 GiB KV = max ngl 22
        self.assertEqual(plan["adapter_config"]["n_gpu_layers"], 22)
        self.assertEqual(adapter.emit_cli(plan), ["llama-server -ngl 22"])

        pb = plan["predicted_benchmark"]
        self.assertIsNotNone(pb)
        self.assertEqual(validate_predicted_benchmark(pb), [])
        self.assertEqual(pb["source"], "predicted")
        self.assertEqual(pb["calibration_tier"], "sku_only")
        self.assertEqual(pb["decode_c1"]["base"]["band_pct"], TIER_BAND_FLOORS_PCT["sku_only"]["decode_c1_base"])

        # All 3 calibration tiers emit exact pre-committed floor bands
        for tier in ("lock_digest", "sku_only", "arch_fallback"):
            pred_t = predict_benchmark(cluster, fabric, graph, adapter, {"ngl": 22}, calibration_tier=tier)
            self.assertEqual(validate_predicted_benchmark(pred_t), [])
            self.assertEqual(pred_t["decode_c1"]["base"]["band_pct"], TIER_BAND_FLOORS_PCT[tier]["decode_c1_base"])
            self.assertEqual(pred_t["node_memory_gib"]["gpu0"]["band_pct"], TIER_BAND_FLOORS_PCT[tier]["memory"])

    def test_incumbent_hysteresis_and_quality_tier_guardrails(self) -> None:
        adapter = SimpleGpuOffloadAdapter()
        cluster, fabric, graph = self._sample_cluster_and_graph()
        # With cpu_bw very close to gpu_bw, ngl=21 is within 1.5% of ngl=22 -> incumbent kept!
        cluster["nodes"][1]["ceilings"]["dram_floor_GB_s"] = 1550.0
        plan = solve_placement(cluster, fabric, graph, adapter, goal="c1", incumbent_candidate={"ngl": 21})
        self.assertEqual(plan["adapter_config"]["n_gpu_layers"], 21)
        self.assertEqual(plan["selection_reason"], "kept_incumbent_within_hysteresis")

        # Quality tier guardrails: Tier A >= 75% of Tier B wins; Tier D excluded if Tier A-C fits
        sibs = [
            {"quant": "BF16", "quality_tier": "tier_a", "active_c1_tok_s": 80.0},
            {"quant": "FP8", "quality_tier": "tier_b", "active_c1_tok_s": 100.0},
            {"quant": "TRELLIS_4BPW", "quality_tier": "tier_d", "active_c1_tok_s": 140.0},
        ]
        filtered = filter_sibling_quality_tiers(sibs)
        self.assertEqual([s["quant"] for s in filtered], ["BF16"])

        # If Tier A is only 60% of Tier B (< 75% rule), drop Tier A so Tier B wins (Tier D still excluded)
        sibs_slow_a = [
            {"quant": "BF16", "quality_tier": "tier_a", "active_c1_tok_s": 60.0},
            {"quant": "FP8", "quality_tier": "tier_b", "active_c1_tok_s": 100.0},
            {"quant": "TRELLIS_4BPW", "quality_tier": "tier_d", "active_c1_tok_s": 140.0},
        ]
        filtered2 = filter_sibling_quality_tiers(sibs_slow_a)
        self.assertEqual([s["quant"] for s in filtered2], ["FP8"])

    def test_select_best_sibling_quant_rules_and_tier_d_unlock(self) -> None:
        # 1. BF16=10 vs FP8=40 vs MXFP4=60: BF16 fails >=75% of FP8 (30), drops Tier A, picks MXFP4
        best1 = select_best_sibling_quant(
            [
                {"quant": "BF16", "quality_tier": "tier_a", "active_c1_tok_s": 10.0},
                {"quant": "FP8", "quality_tier": "tier_b", "active_c1_tok_s": 40.0},
                {"quant": "MXFP4", "quality_tier": "tier_c", "active_c1_tok_s": 60.0},
            ]
        )
        self.assertIsNotNone(best1)
        assert best1 is not None
        self.assertEqual(best1["quant"], "MXFP4")

        # 2. BF16=10 vs FP8=40 (no MXFP4): drops Tier A, picks FP8
        best2 = select_best_sibling_quant(
            [
                {"quant": "BF16", "quality_tier": "tier_a", "active_c1_tok_s": 10.0},
                {"quant": "FP8", "quality_tier": "tier_b", "active_c1_tok_s": 40.0},
            ]
        )
        self.assertIsNotNone(best2)
        assert best2 is not None
        self.assertEqual(best2["quant"], "FP8")

        # 3. BF16=32 vs FP8=40 (32 >= 0.75 * 40 = 30): picks BF16
        best3 = select_best_sibling_quant(
            [
                {"quant": "BF16", "quality_tier": "tier_a", "active_c1_tok_s": 32.0},
                {"quant": "FP8", "quality_tier": "tier_b", "active_c1_tok_s": 40.0},
            ]
        )
        self.assertIsNotNone(best3)
        assert best3 is not None
        self.assertEqual(best3["quant"], "BF16")

        # 4. Tier-D-only family (all Tier A-C OOM) unlocks Tier D when no explicit min_quality blocks it
        tier_d_only = [{"quant": "TRELLIS_4BPW", "quality_tier": "tier_d", "active_c1_tok_s": 55.0}]
        best_d = select_best_sibling_quant(tier_d_only)
        self.assertIsNotNone(best_d)
        assert best_d is not None
        self.assertEqual(best_d["quant"], "TRELLIS_4BPW")

        # 5. allow_compressed=True MUST NOT override explicit min_quality higher than tier_d
        self.assertIsNone(select_best_sibling_quant(tier_d_only, min_quality="tier_c", allow_compressed=True))
        self.assertIsNone(select_best_sibling_quant(tier_d_only, min_quality="tier_b", allow_compressed=True))
        mixed = [
            {"quant": "FP8", "quality_tier": "tier_b", "active_c1_tok_s": 40.0},
            {"quant": "TRELLIS_4BPW", "quality_tier": "tier_d", "active_c1_tok_s": 95.0},
        ]
        best_strict = select_best_sibling_quant(mixed, min_quality="tier_b", allow_compressed=True)
        self.assertIsNotNone(best_strict)
        assert best_strict is not None
        self.assertEqual(best_strict["quant"], "FP8")

    def test_scoped_hash_observer_preserves_typed_inputs_and_unwinds(self) -> None:
        from fabrictune.solver import compute_inputs_sha256, observe_input_hashes

        seen = []
        data = {"one": 1.0, "flag": True}
        digest = compute_inputs_sha256(data)
        with observe_input_hashes(lambda obj, raw, key: seen.append((raw, key))):
            with self.assertRaises(ValueError), observe_input_hashes(lambda *args: None):
                compute_inputs_sha256(data)
                raise ValueError("cancelled")
            self.assertEqual(compute_inputs_sha256(data), digest)
        self.assertEqual(compute_inputs_sha256(data), digest)
        self.assertEqual(seen, [('{"flag":true,"one":1.0}', digest)])

    def test_inputs_sha256_covers_full_graph_and_solver_controls(self) -> None:
        adapter = SimpleGpuOffloadAdapter()
        cluster, fabric, graph = self._sample_cluster_and_graph()
        graph["layers"] = [{"index": 0, "total_bytes": 1000, "active_decode_bytes": 500, "kv_bytes_per_token": 128}]
        graph["extra_tables"] = [{"name": "ple", "bytes": 1024}]

        base_plan = solve_placement(cluster, fabric, graph, adapter, goal="balanced")
        base_sha = base_plan["inputs_sha256"]

        # Changing layer_gib changes inputs_sha256
        g_gib = dict(graph, layer_gib=1.1)
        self.assertNotEqual(solve_placement(cluster, fabric, g_gib, adapter, goal="balanced")["inputs_sha256"], base_sha)

        # Changing a nested LayerGraph field changes inputs_sha256
        g_layers = dict(graph, layers=[{"index": 0, "total_bytes": 2000, "active_decode_bytes": 500, "kv_bytes_per_token": 128}])
        self.assertNotEqual(solve_placement(cluster, fabric, g_layers, adapter, goal="balanced")["inputs_sha256"], base_sha)

        # Changing extra_tables changes inputs_sha256
        g_extra = dict(graph, extra_tables=[{"name": "ple", "bytes": 2048}])
        self.assertNotEqual(solve_placement(cluster, fabric, g_extra, adapter, goal="balanced")["inputs_sha256"], base_sha)

        # Changing incumbent_candidate changes inputs_sha256
        self.assertNotEqual(
            solve_placement(cluster, fabric, graph, adapter, goal="balanced", incumbent_candidate={"ngl": 20})["inputs_sha256"],
            base_sha,
        )

        # Changing equivalence_tol changes inputs_sha256
        self.assertNotEqual(
            solve_placement(cluster, fabric, graph, adapter, goal="balanced", equivalence_tol=0.05)["inputs_sha256"],
            base_sha,
        )

        # Changing prompt_lengths or calibration_tier changes inputs_sha256
        self.assertNotEqual(
            solve_placement(cluster, fabric, graph, adapter, goal="balanced", prompt_lengths=(4096, 16384))["inputs_sha256"],
            base_sha,
        )
        self.assertNotEqual(
            solve_placement(cluster, fabric, graph, adapter, goal="balanced", calibration_tier="arch_fallback")["inputs_sha256"],
            base_sha,
        )


if __name__ == "__main__":
    unittest.main()
