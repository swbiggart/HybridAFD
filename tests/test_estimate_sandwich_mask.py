"""Unit tests for bench/estimate_sandwich_mask.py (exactness, MCKP, LOO, catalog, CLI)."""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from bench import estimate_sandwich_mask as esm
from cli import catalog as cli_catalog

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "bench" / "estimate_sandwich_mask.py"


def _make_platos_key_fixture(num_layers: int = 40) -> dict:
    """Synthetic 40L fixture with elevated sensitivity in L0-2 and L9-15."""
    layers = []
    for i in range(num_layers):
        if i in (0, 1, 2):
            dkl = 0.0022 - 0.0001 * i
        elif 9 <= i <= 15:
            dkl = 0.0025 - 0.00005 * abs(i - 12)
        elif i in (3, 7, 19, 23, 27, 31, 35, 39):
            dkl = 0.0011
        else:
            dkl = 0.0003
        layers.append(
            {
                "layer": i,
                "delta_kl": round(dkl, 6),
                "bytes_gib": 0.90,
                "delta_ms": 0.05 if i in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39) else 0.02,
                "kind": "full_attn" if (i % 4 == 3) else "gdn",
            }
        )
    return {
        "schema": esm.SENSITIVITY_SCHEMA,
        "model": "qwen4-35b-a3b-synthetic",
        "num_layers": num_layers,
        "baseline_all_quant_kl": round(sum(x["delta_kl"] for x in layers), 6),
        "probe_mode": "loo_quantize_one_from_teacher",
        "layers": layers,
    }


class TestEstimateSandwichMask(unittest.TestCase):
    # ------------------------------------------------------------------
    # Mask parsing, formatting, and parity with cli/catalog.py (P2-10)
    # ------------------------------------------------------------------
    def test_mask_roundtrip_and_weight_rule(self) -> None:
        layers = {0, 1, 2, 9, 10, 11, 12, 15, 39}
        ranges = esm.format_layer_mask_ranges(layers)
        self.assertEqual(ranges, "0-2,9-12,15,39")
        self.assertEqual(esm.parse_layer_mask_spec(ranges, 40), layers)
        hx = esm.format_layer_mask_hex(layers, 40)
        self.assertEqual(esm.parse_layer_mask_spec(hx, 40), layers)
        self.assertEqual(
            esm.format_weight_rule(layers, component="moe.*", form="native"),
            "layers.0-2,9-12,15,39.moe.*=native",
        )
        self.assertEqual(
            esm.format_weight_rule(
                layers, component="mlp.*", form="bf16", template="{component}@{ranges}:{form}"
            ),
            "mlp.*@0-2,9-12,15,39:bf16",
        )

    def test_mask_parser_parity_with_cli_catalog(self) -> None:
        valid_cases = [
            ("", 40),
            ("   ", 40),
            ("0", 40),
            ("0-2,9-15,39", 40),
            ("3,1,2,0", 10),
            ("0-0,5-5", 10),
            ("0x0", 40),
            ("0x1", 40),
            ("0x8000000001", 40),
            ("0Xff", 8),
            ("1, ,3-4,", 10),
            ("0-87", 88),
        ]
        for raw, L in valid_cases:
            got = esm.parse_layer_mask_spec(raw, L)
            ref = cli_catalog.parse_layer_mask_spec(raw, L)
            self.assertEqual(got, ref, f"Mismatch on ({raw!r}, {L})")
            self.assertEqual(
                esm.format_layer_mask_ranges(got),
                cli_catalog.format_layer_mask_ranges(ref),
            )

        invalid_cases = [
            ("-1", 10),
            ("10", 10),
            ("5-3", 10),
            ("0-10", 10),
            ("1-2-3", 10),
            ("0x100", 8),
            ("-0x1", 8),
            ("abc", 10),
            ("0-abc", 10),
        ]
        for raw, L in invalid_cases:
            with self.assertRaises(ValueError, msg=f"Expected esm ValueError for ({raw!r}, {L})"):
                esm.parse_layer_mask_spec(raw, L)
            with self.assertRaises(ValueError, msg=f"Expected cli ValueError for ({raw!r}, {L})"):
                cli_catalog.parse_layer_mask_spec(raw, L)

    # ------------------------------------------------------------------
    # Exact-K solver, baselines, shapes & unrounded precision (P1-3, P3)
    # ------------------------------------------------------------------
    def test_exact_k_beats_prefix_and_bookend_on_key_zone_profile(self) -> None:
        norm = esm.normalize_sensitivity_data(_make_platos_key_fixture(40))
        res = esm.solve_exact_k(norm, 10)
        opt = res["optimal"]
        self.assertEqual(opt["layers"], [0, 1, 2, 9, 10, 11, 12, 13, 14, 15])
        self.assertEqual(opt["geometry"]["shape"], "platos_key_sandwich")
        self.assertGreater(res["advantage_vs_prefix"]["extra_kl_saved"], 0.0)
        self.assertGreater(res["advantage_vs_best_bookend"]["extra_kl_saved"], 0.0)
        self.assertEqual(res["baselines"]["platos_key"]["geometry"]["key_zone_coverage_pct"], 100.0)

    def test_micro_deltas_1e7_no_premature_rounding(self) -> None:
        """P1-3: comparisons, advantage_vs_*, bookend, sweep & verification stay unrounded."""
        layers = []
        for i in range(10):
            # Prefix (0,1) = 2e-7; peak (4,5) = 5e-7; rest = 1e-7
            if i in (4, 5):
                d = 2.5e-7
            else:
                d = 1.0e-7
            layers.append({"layer": i, "delta_kl": d, "bytes_gib": 0.5})
        norm = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "model": "fp8-micro",
                "num_layers": 10,
                "probe_mode": "loo_quantize_one_from_teacher",
                "layers": layers,
            }
        )
        res = esm.solve_exact_k(norm, 2)
        # Sum all = 8*1e-7 + 2*2.5e-7 = 1.3e-6
        # Prefix saves 2e-7 -> pred_kl = 1.1e-6; Opt saves 5e-7 -> pred_kl = 0.8e-6
        # Extra saved = 3e-7; rel reduction = 3e-7 / 1.1e-6 = 27.2727...%
        adv = res["advantage_vs_prefix"]
        self.assertAlmostEqual(adv["extra_kl_saved"], 3e-7, places=14)
        self.assertAlmostEqual(adv["predicted_kl_reduction_pct"], 100.0 * 3.0 / 11.0, places=9)

        fr = esm.sweep_k_frontier(norm)
        self.assertAlmostEqual(fr["points"][1]["marginal_kl_saved"], 2.5e-7, places=14)

        ver = esm.verify_mask_additivity(
            norm,
            [
                {"name": "opt", "layers": [4, 5], "measured_kl": 8.0e-7},
                {"name": "prefix", "layers": [0, 1], "measured_kl": 1.1e-6},
            ],
        )
        self.assertAlmostEqual(ver["mae_kl"], 0.0, places=15)
        self.assertEqual(ver["pairwise_rank_concordance"], 1.0)

    def test_shape_classification_mid_block_vs_sandwich_and_key_zone_rounding(self) -> None:
        # P3: single contiguous interior block 5-20 is mid_block, NOT platos_key_sandwich
        self.assertEqual(esm.classify_mask_shape(list(range(5, 21)), 40)["shape"], "mid_block")
        # Multi-segment with entry + key zone IS platos_key_sandwich
        self.assertEqual(
            esm.classify_mask_shape([0, 1, 9, 10, 11, 12, 13, 14, 15], 40)["shape"],
            "platos_key_sandwich",
        )
        # Deterministic half-up key-zone bounds (0.22 * 25 = 5.5 -> 6, 0.38 * 25 = 9.5 -> 10)
        self.assertEqual(esm.plato_key_zone_indices(25), [6, 7, 8, 9, 10])
        # For L=15: 0.22*15=3.3 -> 3, 0.38*15=5.7 -> 6
        self.assertEqual(esm.plato_key_zone_indices(15), [3, 4, 5, 6])

    def test_pins_exclusions_bookend_and_prefix_constrained_naming(self) -> None:
        norm = esm.normalize_sensitivity_data(_make_platos_key_fixture(20))
        res = esm.solve_exact_k(norm, 5, pin_layers={19}, exclude_layers={9, 10})
        sel = set(res["optimal"]["layers"])
        self.assertIn(19, sel)
        self.assertNotIn(9, sel)
        self.assertNotIn(10, sel)
        self.assertEqual(len(sel), 5)
        # P3: prefix renamed to prefix_constrained when altered by pins/exclusions
        self.assertEqual(res["baselines"]["prefix"]["name"], "prefix_constrained")
        # P3: best_bookend now honors pins & exclusions instead of returning None
        bk = res["baselines"]["best_bookend"]
        self.assertIsNotNone(bk)
        self.assertEqual(bk["name"], "bookend_constrained_3+1")
        self.assertEqual(bk["layers"], [0, 1, 2, 18, 19])
        self.assertIn(19, bk["layers"])
        self.assertNotIn(9, bk["layers"])
        self.assertNotIn(10, bk["layers"])
        self.assertEqual(len(bk["layers"]), 5)

        # P3: platos_key entry protection stays consistent whether pins are empty or non-empty
        m_no_pin = esm.build_platos_key_mask(20, 6)
        m_with_pin = esm.build_platos_key_mask(20, 6, pin_layers={19})
        self.assertTrue({0, 1}.issubset(set(m_no_pin)))
        self.assertTrue({0, 1, 19}.issubset(set(m_with_pin)))

    # ------------------------------------------------------------------
    # P1-1 & P1-2: Knapsack pins, baseline identity, negative deltas, fuzz
    # ------------------------------------------------------------------
    def test_p1_1_knapsack_pinned_unmeasured_fails_closed(self) -> None:
        raw = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "model": "partial-40",
            "num_layers": 40,
            "probe_mode": "loo_quantize_one_from_teacher",
            "layers": [{"layer": i, "delta_kl": 0.001, "bytes_gib": 0.5} for i in range(3, 40)],
        }
        norm = esm.normalize_sensitivity_data(raw)
        self.assertEqual(norm["measured_layer_count"], 37)
        self.assertTrue(any("Partial sensitivity data" in w for w in norm["warnings"]))
        with self.assertRaises(esm.EstimatorError):
            esm.solve_budget_knapsack(norm, budget_gib=3.0, pin_layers={0, 1, 2})
        with self.assertRaises(esm.EstimatorError):
            esm.solve_exact_k(norm, 5, pin_layers={0})

    def test_p1_1_knapsack_pinned_zero_cost_zero_kl_promoted_option(self) -> None:
        raw = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "model": "zero-cost-pin",
            "num_layers": 3,
            "probe_mode": "loo_quantize_one_from_teacher",
            "layers": [
                {
                    "layer": 0,
                    "options": [
                        {"name": "quant", "is_baseline": True, "delta_kl_saved": 0.0, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "free_tier", "delta_kl_saved": 0.0, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "costly", "delta_kl_saved": 0.002, "extra_gib": 5.0, "extra_ms": 1.0},
                    ],
                },
                {"layer": 1, "delta_kl": 0.001, "bytes_gib": 0.5, "delta_ms": 0.1},
                {"layer": 2, "delta_kl": 0.003, "bytes_gib": 0.5, "delta_ms": 0.1},
            ],
        }
        norm = esm.normalize_sensitivity_data(raw)
        res = esm.solve_budget_knapsack(norm, budget_gib=0.6, max_delta_ms=0.2, pin_layers={0})
        self.assertTrue(res["feasible"])
        self.assertEqual(res["layers"], [0, 2])
        self.assertEqual(res["tier_assignments"]["0"], "free_tier")
        self.assertEqual(res["tier_assignments"]["2"], "promoted")

    def test_p1_2_baseline_identity_rejects_missing_and_duplicates_and_handles_neg_zero_cost(self) -> None:
        # Missing zero-cost baseline -> fail closed
        no_base = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "num_layers": 2,
            "probe_mode": "loo_quantize_one_from_teacher",
            "layers": [
                {
                    "layer": 0,
                    "options": [
                        {"name": "fp8", "delta_kl_saved": 0.001, "extra_gib": 0.5, "extra_ms": 0.1},
                        {"name": "bf16", "delta_kl_saved": 0.002, "extra_gib": 1.0, "extra_ms": 0.2},
                    ],
                },
                {
                    "layer": 1,
                    "options": [
                        {"name": "quant", "delta_kl_saved": 0.0, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "bf16", "delta_kl_saved": 0.002, "extra_gib": 1.0, "extra_ms": 0.2},
                    ],
                },
            ],
        }
        with self.assertRaises(esm.EstimatorError):
            esm.normalize_sensitivity_data(no_base)

        # Duplicate option names -> fail closed
        dup_opt = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "num_layers": 1,
            "probe_mode": "loo_quantize_one_from_teacher",
            "layers": [
                {
                    "layer": 0,
                    "options": [
                        {"name": "quant", "delta_kl_saved": 0.0, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "quant", "delta_kl_saved": 0.003, "extra_gib": 0.5, "extra_ms": 0.1},
                    ],
                }
            ],
        }
        with self.assertRaises(esm.EstimatorError):
            esm.normalize_sensitivity_data(dup_opt)

        # Zero-cost negative-delta non-baseline option must NOT displace true baseline
        neg_zero = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "num_layers": 2,
            "probe_mode": "loo_quantize_one_from_teacher",
            "layers": [
                {
                    "layer": 0,
                    "options": [
                        {"name": "bad_zero", "delta_kl_saved": -0.005, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "quant", "delta_kl_saved": 0.0, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "bf16", "delta_kl_saved": 0.001, "extra_gib": 2.0, "extra_ms": 0.5},
                    ],
                },
                {"layer": 1, "delta_kl": 0.002, "bytes_gib": 0.5, "delta_ms": 0.1},
            ],
        }
        norm = esm.normalize_sensitivity_data(neg_zero)
        res = esm.solve_budget_knapsack(norm, budget_gib=0.5, max_delta_ms=0.2)
        self.assertTrue(res["feasible"])
        # Layer 0 must stay on baseline ("quant", 0.0), NOT report quant as promoted!
        self.assertEqual(res["layers"], [1])
        self.assertAlmostEqual(res["predicted_kl_saved"], 0.002, places=12)

    def test_exact_2d_knapsack_matches_bruteforce_mckp(self) -> None:
        layers = []
        costs = [
            (0.0010, 0.4, 0.02, 0.0024, 1.1, 0.09),
            (0.0018, 0.6, 0.05, 0.0026, 1.0, 0.07),
            (0.0005, 0.3, 0.01, 0.0029, 1.3, 0.12),
            (0.0021, 0.8, 0.06, 0.0030, 1.4, 0.11),
            (0.0012, 0.5, 0.04, 0.0022, 0.9, 0.08),
            (0.0009, 0.2, 0.03, 0.0017, 0.7, 0.05),
            (0.0016, 0.7, 0.02, 0.0035, 1.5, 0.14),
        ]
        for i, (k1, g1, t1, k2, g2, t2) in enumerate(costs):
            layers.append(
                {
                    "layer": i,
                    "options": [
                        {"name": "mxfp8", "delta_kl_saved": 0.0, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "fp8", "delta_kl_saved": k1, "extra_gib": g1, "extra_ms": t1},
                        {"name": "bf16", "delta_kl_saved": k2, "extra_gib": g2, "extra_ms": t2},
                    ],
                }
            )
        norm = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "model": "tiny-mckp",
                "num_layers": 7,
                "probe_mode": "loo_quantize_one_from_teacher",
                "baseline_all_quant_kl": 0.05,
                "layers": layers,
            }
        )

        budget_gib = 3.2
        max_ms = 0.25
        res = esm.solve_budget_knapsack(norm, budget_gib=budget_gib, max_delta_ms=max_ms)
        self.assertTrue(res["feasible"])
        self.assertLessEqual(res["extra_gib"], budget_gib + 1e-12)
        self.assertLessEqual(res["extra_ms"], max_ms + 1e-12)

        best_bf = -1.0
        for combo in itertools.product(range(3), repeat=7):
            g = sum(layers[i]["options"][c]["extra_gib"] for i, c in enumerate(combo))
            t = sum(layers[i]["options"][c]["extra_ms"] for i, c in enumerate(combo))
            if g <= budget_gib + 1e-12 and t <= max_ms + 1e-12:
                v = sum(layers[i]["options"][c]["delta_kl_saved"] for i, c in enumerate(combo))
                if v > best_bf:
                    best_bf = v
        self.assertAlmostEqual(res["predicted_kl_saved"], best_bf, places=12)

    def test_exact_2d_knapsack_adversarial_fuzz_vs_bruteforce(self) -> None:
        """Randomized fuzz with negative deltas, zero-cost tiers, pins, exclusions & max_layers."""
        rng = random.Random(20261212)
        for trial in range(120):
            n = 5
            layers = []
            for i in range(n):
                opts = [
                    {
                        "name": "base",
                        "is_baseline": True,
                        "delta_kl_saved": 0.0,
                        "extra_gib": 0.0,
                        "extra_ms": 0.0,
                    }
                ]
                for j in range(1, 3):
                    g = 0.0 if rng.random() < 0.2 else round(rng.uniform(0.1, 1.0), 3)
                    t = 0.0 if rng.random() < 0.2 else round(rng.uniform(0.01, 0.15), 3)
                    k = 0.0 if rng.random() < 0.2 else round(rng.uniform(-0.002, 0.003), 5)
                    opts.append({"name": f"q{j}", "delta_kl_saved": k, "extra_gib": g, "extra_ms": t})
                layers.append({"layer": i, "options": opts})
            norm = esm.normalize_sensitivity_data(
                {
                    "schema": esm.SENSITIVITY_SCHEMA,
                    "model": f"fuzz-{trial}",
                    "num_layers": n,
                    "probe_mode": "loo_quantize_one_from_teacher",
                    "layers": layers,
                }
            )
            pins = {i for i in range(n) if rng.random() < 0.25}
            excl = {i for i in range(n) if i not in pins and rng.random() < 0.15}
            bgib = round(rng.uniform(0.0, 3.0), 3)
            bms = round(rng.uniform(0.0, 0.45), 3)
            max_l = rng.choice([None, len(pins), len(pins) + 1, n])
            res = esm.solve_budget_knapsack(
                norm,
                budget_gib=bgib,
                max_delta_ms=bms,
                max_layers=max_l,
                pin_layers=pins,
                exclude_layers=excl,
            )

            choices = []
            for i in range(n):
                if i in excl:
                    choices.append([0])
                elif i in pins:
                    choices.append([1, 2])
                else:
                    choices.append([0, 1, 2])
            best_bf = None
            for combo in itertools.product(*choices):
                cnt = sum(1 for c in combo if c != 0)
                if max_l is not None and cnt > max_l:
                    continue
                g = sum(layers[i]["options"][c]["extra_gib"] for i, c in enumerate(combo))
                t = sum(layers[i]["options"][c]["extra_ms"] for i, c in enumerate(combo))
                if g <= bgib + 1e-12 and t <= bms + 1e-12:
                    v = sum(layers[i]["options"][c]["delta_kl_saved"] for i, c in enumerate(combo))
                    if best_bf is None or v > best_bf:
                        best_bf = v
            if best_bf is None:
                self.assertFalse(res["feasible"], f"Trial {trial} should be infeasible")
            else:
                self.assertTrue(res["feasible"], f"Trial {trial} should be feasible")
                self.assertAlmostEqual(res["predicted_kl_saved"], best_bf, places=10)
                self.assertTrue(pins.issubset(set(res["layers"])))
                self.assertTrue(excl.isdisjoint(set(res["layers"])))
                if max_l is not None:
                    self.assertLessEqual(res["k"], max_l)

    def test_p3_knapsack_tie_break_and_cumulative_cost_precision(self) -> None:
        # Uniform data: exact-K and knapsack must both pick [0, 1, 2]
        uniform = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "model": "uniform-8",
            "num_layers": 8,
            "probe_mode": "loo_quantize_one_from_teacher",
            "layers": [{"layer": i, "delta_kl": 0.001, "bytes_gib": 0.5} for i in range(8)],
        }
        norm = esm.normalize_sensitivity_data(uniform)
        ek = esm.solve_exact_k(norm, 3)
        bk = esm.solve_budget_knapsack(norm, budget_gib=1.5)
        self.assertEqual(ek["optimal"]["layers"], [0, 1, 2])
        self.assertEqual(bk["layers"], [0, 1, 2])
        # Uniform knee must be None (no diminishing-returns peak above diagonal)
        fr = esm.sweep_k_frontier(norm)
        self.assertIsNone(fr["recommended_knee_k"])

        # Cumulative float precision: 93 * 0.1000004 = 9.3000372 > 9.3 must NOT pick all 93!
        drift = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "model": "drift-93",
            "num_layers": 93,
            "probe_mode": "loo_quantize_one_from_teacher",
            "layers": [{"layer": i, "delta_kl": 0.001, "bytes_gib": 0.1000004} for i in range(93)],
        }
        norm_d = esm.normalize_sensitivity_data(drift)
        bk_d = esm.solve_budget_knapsack(norm_d, budget_gib=9.3)
        self.assertTrue(bk_d["feasible"])
        self.assertEqual(bk_d["k"], 92)
        self.assertLessEqual(bk_d["extra_gib"], 9.3 + 1e-12)

    def test_p2_9_2d_knapsack_scale_and_state_cap(self) -> None:
        """2D 3-tier knapsack uses bisect skyline deterministically and enforces max_dp_states."""
        rng = random.Random(77)
        layers = []
        for i in range(32):
            g1 = round(rng.uniform(0.1, 1.0), 2)
            t1 = round(rng.uniform(0.01, 0.15), 2)
            k1 = round(rng.uniform(0.0002, 0.0030), 5)
            g2 = round(g1 + rng.uniform(0.1, 1.0), 2)
            t2 = round(t1 + rng.uniform(0.01, 0.15), 2)
            k2 = round(k1 + rng.uniform(0.0001, 0.0030), 5)
            layers.append(
                {
                    "layer": i,
                    "options": [
                        {"name": "q0", "delta_kl_saved": 0.0, "extra_gib": 0.0, "extra_ms": 0.0},
                        {"name": "q1", "delta_kl_saved": k1, "extra_gib": g1, "extra_ms": t1},
                        {"name": "q2", "delta_kl_saved": k2, "extra_gib": g2, "extra_ms": t2},
                    ],
                }
            )
        norm = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "model": "scale-32L",
                "num_layers": 32,
                "probe_mode": "loo_quantize_one_from_teacher",
                "layers": layers,
            }
        )
        t0 = time.perf_counter()
        res = esm.solve_budget_knapsack(norm, budget_gib=16.0, max_delta_ms=2.2)
        elapsed = time.perf_counter() - t0
        self.assertTrue(res["feasible"])
        self.assertGreater(res["pareto_frontier_states"], 100)
        self.assertLessEqual(res["extra_gib"], 16.0 + 1e-12)
        self.assertLessEqual(res["extra_ms"], 2.2 + 1e-12)
        # Generous non-flaky CI guard (~100x headroom on fast hosts)
        self.assertLess(elapsed, 30.0, f"32L 2D 3-tier took unexpectedly long: {elapsed:.2f}s")

        # Hard cap on DP states must raise ERR_DP_STATE_LIMIT
        with self.assertRaises(esm.EstimatorError) as ctx:
            esm.solve_budget_knapsack(norm, budget_gib=16.0, max_delta_ms=2.2, max_dp_states=50)
        self.assertEqual(ctx.exception.code, "ERR_DP_STATE_LIMIT")

    # ------------------------------------------------------------------
    # P1-4: Probe-mode anchoring & global additivity gap
    # ------------------------------------------------------------------
    def test_p1_4_teacher_loo_reproduces_own_probes_despite_global_gap(self) -> None:
        raw = {
            "schema": esm.SENSITIVITY_SCHEMA,
            "model": "gap-test",
            "num_layers": 4,
            "probe_mode": "loo_quantize_one_from_teacher",
            "baseline_all_quant_kl": 0.10,  # sum(delta_kl) = 0.04 -> gap = +0.06
            "layers": [
                {"layer": 0, "delta_kl": 0.001, "bytes_gib": 1.0},
                {"layer": 1, "delta_kl": 0.009, "bytes_gib": 1.0},
                {"layer": 2, "delta_kl": 0.010, "bytes_gib": 1.0},
                {"layer": 3, "delta_kl": 0.020, "bytes_gib": 1.0},
            ],
        }
        norm = esm.normalize_sensitivity_data(raw)
        self.assertEqual(norm["anchor_mode"], "teacher_loo")
        self.assertAlmostEqual(norm["sum_loo_delta_kl"], 0.04, places=12)
        self.assertAlmostEqual(norm["global_additivity_gap"], 0.06, places=12)
        self.assertAlmostEqual(norm["global_additivity_ratio"], 2.5, places=12)
        # LOO probe quantizing only layer 0 (mask [1,2,3]) must predict exact 0.001!
        ev = esm.evaluate_binary_mask(norm, [1, 2, 3])
        self.assertAlmostEqual(ev["predicted_kl"], 0.001, places=12)
        self.assertAlmostEqual(ev["scaled_predicted_kl"], 0.0025, places=12)

    def test_p1_4_promote_one_mode_clamping_and_validation(self) -> None:
        # Negative baseline rejected
        with self.assertRaises(esm.EstimatorError):
            esm.normalize_sensitivity_data(
                {
                    "schema": esm.SENSITIVITY_SCHEMA,
                    "num_layers": 2,
                    "probe_mode": "loo_quantize_one_from_teacher",
                    "baseline_all_quant_kl": -0.01,
                    "layers": [{"layer": 0, "delta_kl": 0.01}, {"layer": 1, "delta_kl": 0.01}],
                }
            )
        # loo_promote_one_from_all_quant without baseline rejected
        with self.assertRaises(esm.EstimatorError):
            esm.normalize_sensitivity_data(
                {
                    "schema": esm.SENSITIVITY_SCHEMA,
                    "num_layers": 2,
                    "probe_mode": "loo_promote_one_from_all_quant",
                    "layers": [{"layer": 0, "delta_kl": 0.01}, {"layer": 1, "delta_kl": 0.01}],
                }
            )
        # Sub-additive baseline < sum(delta_kl): clamping flagged honestly, no 150% or bogus 0% gain
        norm = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "num_layers": 3,
                "probe_mode": "loo_promote_one_from_all_quant",
                "baseline_all_quant_kl": 0.02,
                "layers": [
                    {"layer": 0, "delta_kl": 0.012, "bytes_gib": 1.0},
                    {"layer": 1, "delta_kl": 0.012, "bytes_gib": 1.0},
                    {"layer": 2, "delta_kl": 0.018, "bytes_gib": 1.0},
                ],
            }
        )
        # Single-layer promote-one probe [2] reproduces baseline - 0.018 = 0.002 exactly
        self.assertAlmostEqual(esm.evaluate_binary_mask(norm, [2])["predicted_kl"], 0.002, places=12)
        # Promoting K=2: prefix [0,1] saves 0.024 > 0.02 -> clamped below zero!
        ek = esm.solve_exact_k(norm, 2)
        self.assertTrue(ek["optimal"]["clamped_below_zero"])
        self.assertIsNone(ek["optimal"]["pct_of_baseline_kl_saved"])
        self.assertGreater(ek["optimal"]["unclamped_pct_of_anchor_kl_saved"], 100.0)
        self.assertTrue(ek["advantage_vs_prefix"]["ref_clamped_below_zero"])
        self.assertIsNone(ek["advantage_vs_prefix"]["predicted_kl_reduction_pct"])
        self.assertGreater(ek["advantage_vs_prefix"]["extra_kl_saved"], 0.0)

    # ------------------------------------------------------------------
    # P2-5, P2-6, P2-7: Catalog handling & honesty of measured mode
    # ------------------------------------------------------------------
    def test_p2_6_catalog_backbone_layers_dense_and_mask_support(self) -> None:
        nemotron = esm.lookup_catalog_model("nemotron-3-super-120b-nvfp4")
        self.assertEqual(esm.catalog_num_layers(nemotron), 88)
        self.assertTrue(esm.catalog_supports_local_layer_mask(nemotron))

        ds = esm.lookup_catalog_model("deepseek-v41-flash")
        self.assertFalse(esm.catalog_supports_local_layer_mask(ds))

        glm = esm.lookup_catalog_model("glm-5.3-flash-fp8")
        self.assertEqual(esm.catalog_num_layers(glm), 45)
        self.assertEqual(esm.catalog_dense_layer_indices(glm), [0, 1, 2])

        inkling = esm.lookup_catalog_model("inkling2-mini-nvfp4")
        self.assertTrue(esm.catalog_supports_local_layer_mask(inkling))

        # GLM LOO probe plan with moe.* must skip dense layers 0-2 automatically!
        loo = esm.emit_loo_masks(
            45,
            dense_layers=set(esm.catalog_dense_layer_indices(glm)),
            catalog_model=esm.catalog_model_summary(glm),
        )
        self.assertEqual(loo["probe_count"], 42)
        self.assertEqual(loo["skipped_dense_layers"], [0, 1, 2])
        self.assertEqual(loo["probes"][0]["target_layer"], 3)
        self.assertFalse(loo["hybridafd_local_layer_mask_supported"])

    def test_p2_7_measured_mode_honesty_schema_probe_mode_and_missing_bytes(self) -> None:
        # Invalid schema rejected
        with self.assertRaises(esm.EstimatorError):
            esm.normalize_sensitivity_data(
                {"schema": "wrong.v99", "num_layers": 2, "layers": [{"layer": 0, "delta_kl": 0.01}]}
            )
        # Omitted probe_mode -> "unspecified" (not fabricated) & missing bytes -> extra_gib is None
        norm = esm.normalize_sensitivity_data(
            {
                "num_layers": 3,
                "layers": [
                    {"layer": 0, "delta_kl": 0.002},
                    {"layer": 1, "delta_kl": 0.005},
                    {"layer": 2, "delta_kl": 0.001},
                ],
            }
        )
        self.assertEqual(norm["probe_mode"], "unspecified")
        self.assertTrue(any("probe_mode" in w for w in norm["warnings"]))
        ek = esm.solve_exact_k(norm, 1)
        self.assertIsNone(ek["optimal"]["extra_gib"])
        self.assertEqual(ek["optimal"]["cost_unit"], "layer_count")
        # Requesting --budget-gib without explicit bytes fails closed!
        with self.assertRaises(esm.EstimatorError):
            esm.solve_budget_knapsack(norm, budget_gib=2.0)

    # ------------------------------------------------------------------
    # P2-8: Additivity verification edge cases
    # ------------------------------------------------------------------
    def test_p2_8_additivity_verifier_validation_zero_measured_and_ties(self) -> None:
        norm = esm.normalize_sensitivity_data(_make_platos_key_fixture(10))
        # Negative measured_kl rejected
        with self.assertRaises(esm.EstimatorError):
            esm.verify_mask_additivity(norm, [{"name": "neg", "layers": [0], "measured_kl": -0.001}])
        # Float / bool / OOB / duplicate layer rejected
        for bad in ([1.9], [True], [10], [-1], [1, 1]):
            with self.assertRaises(esm.EstimatorError):
                esm.verify_mask_additivity(norm, [{"name": "bad", "layers": bad, "measured_kl": 0.01}])

        # Zero measured_kl with non-zero predicted_kl must NOT be called additive 0% error!
        ver_zero = esm.verify_mask_additivity(
            norm,
            [
                {"name": "zero_meas_nonzero_pred", "layers": [0, 1], "measured_kl": 0.0},
                {"name": "exact_zero", "layers": list(range(10)), "measured_kl": 0.0},
            ],
        )
        self.assertIsNone(ver_zero["masks"][0]["abs_error_pct"])
        self.assertEqual(ver_zero["masks"][0]["regime"], "non_zero_prediction_at_zero_measured")
        self.assertEqual(ver_zero["masks"][1]["abs_error_pct"], 0.0)
        self.assertEqual(ver_zero["masks"][1]["regime"], "additive")

        # One-sided tie must NOT count as discordant!
        ver_tie = esm.verify_mask_additivity(
            norm,
            [
                {"name": "a", "layers": [0, 1], "measured_kl": 0.010},
                {"name": "b", "layers": [0, 2], "measured_kl": 0.010},  # meas tied, pred differs
                {"name": "c", "layers": [0, 1, 2, 9], "measured_kl": 0.005},
            ],
        )
        self.assertEqual(ver_tie["discordant_pairs"], 0)
        self.assertEqual(ver_tie["tied_pairs"]["meas_only"], 1)
        self.assertEqual(ver_tie["concordant_pairs"], 2)
        self.assertEqual(ver_tie["pairwise_rank_concordance"], 1.0)
        self.assertIsNotNone(ver_tie["kendall_tau_b"])

    # ------------------------------------------------------------------
    # Sweep, LOO emitter, Static prior & CLI end-to-end (P2-6, P3)
    # ------------------------------------------------------------------
    def test_sweep_k_finds_knee_and_handles_all_nonpositive(self) -> None:
        norm = esm.normalize_sensitivity_data(_make_platos_key_fixture(40))
        fr = esm.sweep_k_frontier(norm)
        self.assertGreaterEqual(fr["recommended_knee_k"], 8)
        self.assertLessEqual(fr["recommended_knee_k"], 20)
        self.assertEqual(len(fr["points"]), 41)

        neg_norm = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "num_layers": 5,
                "probe_mode": "loo_quantize_one_from_teacher",
                "layers": [{"layer": i, "delta_kl": -0.001} for i in range(5)],
            }
        )
        self.assertIsNone(esm.sweep_k_frontier(neg_norm)["recommended_knee_k"])

    def test_static_prior_pins_exclusions_dense_guard_and_dedup(self) -> None:
        # dense_layers > K must fail closed
        with self.assertRaises(esm.EstimatorError):
            esm.generate_static_prior_candidates(20, 2, dense_layers={0, 1, 2})

        prior = esm.generate_static_prior_candidates(
            40,
            12,
            dense_layers={0, 1, 2},
            full_attn_layers={3, 7, 11, 15, 19, 23, 27, 31, 35, 39},
            pin_layers={39},
            exclude_layers={5},
        )
        self.assertEqual(prior["provenance"], "heuristic_prior_unmeasured")
        for c in prior["candidates"]:
            self.assertIn(39, c["layers"])
            self.assertNotIn(5, c["layers"])
            self.assertEqual(c["k"], 12)

        for k in (2, 3):
            rows = esm.generate_static_prior_candidates(20, k)["candidates"]
            by_name = {row["name"]: row["layers"] for row in rows}
            self.assertEqual(by_name[f"tail{k}"], list(range(20 - k, 20)))
            self.assertNotIn(f"bookend_tail{k}", by_name)

        # Dedup check: when attention layers match key zone / no new mask, no duplicate entries
        dedup_prior = esm.generate_static_prior_candidates(
            20,
            6,
            dense_layers={0, 1},
            full_attn_layers={4, 5, 6, 7},
        )
        mask_tuples = [tuple(c["layers"]) for c in dedup_prior["candidates"]]
        self.assertEqual(len(mask_tuples), len(set(mask_tuples)))

    def test_cli_json_end_to_end_and_typed_errors(self) -> None:
        fixture = _make_platos_key_fixture(40)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sens.json"
            p.write_text(json.dumps(fixture), encoding="utf-8")

            # 1. Valid combined --k + --budget-gib + --model
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--sensitivity",
                    str(p),
                    "--model",
                    "qwen4-35b-fp8",
                    "--k",
                    "10",
                    "--budget-gib",
                    "9.0",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["schema"], esm.SCHEMA_VERSION)
            self.assertEqual(data["exact_k"]["optimal"]["layers"], [0, 1, 2, 9, 10, 11, 12, 13, 14, 15])
            self.assertTrue(data["budget_knapsack"]["feasible"])
            self.assertEqual(data["budget_knapsack"]["k"], 10)
            self.assertEqual(data["budget_knapsack"]["max_layers"], 10)
            self.assertTrue(data["catalog_model"]["supports_local_layer_mask"])

            # 2. Combined --k 4 --budget-gib 9.0 genuinely caps knapsack at <= 4 layers!
            proc_cap = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--sensitivity",
                    str(p),
                    "--k",
                    "4",
                    "--budget-gib",
                    "9.0",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            data_cap = json.loads(proc_cap.stdout)
            self.assertEqual(data_cap["budget_knapsack"]["k"], 4)

            # 3. --model layer mismatch fails closed with typed JSON error & exit 2
            proc_mis = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--sensitivity",
                    str(p),
                    "--model",
                    "glm-5.3-flash-fp8",
                    "--k",
                    "10",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_mis.returncode, 2)
            err_mis = json.loads(proc_mis.stdout)
            self.assertFalse(err_mis["ok"])
            self.assertEqual(err_mis["code"], "ERR_INVALID_ARGS")

            # 4. Infeasible budget knapsack returns exit 1 with structured JSON
            proc_inf = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--sensitivity",
                    str(p),
                    "--budget-gib",
                    "1.0",
                    "--pin-layers",
                    "0-2",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_inf.returncode, 1)
            err_inf = json.loads(proc_inf.stdout)
            self.assertFalse(err_inf["ok"])
            self.assertFalse(err_inf["budget_knapsack"]["feasible"])

            # 5. Negative --num-layers rejected with typed JSON error & exit 2
            proc_neg = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--num-layers",
                    "-5",
                    "--emit-loo-masks",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_neg.returncode, 2)
            err_neg = json.loads(proc_neg.stdout)
            self.assertFalse(err_neg["ok"])
            self.assertEqual(err_neg["code"], "ERR_INVALID_ARGS")

            # 6. Directory passed to --sensitivity, bad --rule-template, and bad argparse flag emit typed JSON
            for bad_args in (
                ["--sensitivity", str(td), "--json"],
                ["--emit-loo-masks", "--num-layers", "4", "--rule-template", "{0}", "--json"],
                ["--emit-loo-masks", "--num-layers", "4", "--rule-template", "{bogus}", "--json"],
                ["--emit-loo-masks", "--num-layers", "4", "--rule-template", "{ranges.missing}", "--json"],
                ["--emit-loo-masks", "--num-layers", "4", "--rule-template", "{ranges[bad]}", "--json"],
                ["--k", "not_an_int", "--json"],
            ):
                proc_bad = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), *bad_args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc_bad.returncode, 2, f"Expected exit 2 for {bad_args}")
                err_bad = json.loads(proc_bad.stdout)
                self.assertIs(err_bad["ok"], False)
                if "--rule-template" in bad_args:
                    self.assertIn("Invalid --rule-template", err_bad["message"])
                self.assertEqual(err_bad["code"], "ERR_INVALID_ARGS")

    def test_p3_polish_missing_option_kl_warnings_and_static_prior_dense_consistency(self) -> None:
        # P3-a: non-baseline option missing delta_kl_saved/delta_kl fails closed
        with self.assertRaises(esm.EstimatorError):
            esm.normalize_sensitivity_data(
                {
                    "schema": esm.SENSITIVITY_SCHEMA,
                    "num_layers": 1,
                    "probe_mode": "loo_quantize_one_from_teacher",
                    "layers": [
                        {
                            "layer": 0,
                            "options": [
                                {"name": "quant", "extra_gib": 0.0, "extra_ms": 0.0},
                                {"name": "fp8", "extra_gib": 0.5, "extra_ms": 0.1},
                            ],
                        }
                    ],
                }
            )

        # P3-e: sanity warnings for promote-one single-layer overshoot, negative teacher sum, and fisher proxy
        n_over = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "num_layers": 2,
                "probe_mode": "loo_promote_one_from_all_quant",
                "baseline_all_quant_kl": 0.01,
                "layers": [{"layer": 0, "delta_kl": 0.02}, {"layer": 1, "delta_kl": 0.005}],
            }
        )
        self.assertTrue(any("Promote-one anomaly" in w for w in n_over["warnings"]))

        n_neg = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "num_layers": 2,
                "probe_mode": "loo_quantize_one_from_teacher",
                "layers": [{"layer": 0, "delta_kl": -0.003}, {"layer": 1, "delta_kl": 0.001}],
            }
        )
        self.assertTrue(any("negative" in w.lower() for w in n_neg["warnings"]))

        n_proxy = esm.normalize_sensitivity_data(
            {
                "schema": esm.SENSITIVITY_SCHEMA,
                "num_layers": 2,
                "probe_mode": "fisher_h_out_proxy",
                "layers": [{"layer": 0, "delta_kl": 1.0}, {"layer": 1, "delta_kl": 2.0}],
            }
        )
        self.assertTrue(any("proxy sensitivity units" in w for w in n_proxy["warnings"]))

        # P3-d: static-prior keeps ALL dense layers in every candidate (never dropped by bookend)
        glm_prior = esm.generate_static_prior_candidates(
            78, 5, dense_layers={0, 1, 2}
        )
        for cand in glm_prior["candidates"]:
            self.assertTrue({0, 1, 2}.issubset(set(cand["layers"])), f"Dense layer dropped in {cand}")

        # P3-d: CLI --model glm-5.3-flash-fp8 --static-prior --k 2 warns transparently instead of silently dropping dense
        proc_k2 = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--model",
                "glm-5.3-flash-fp8",
                "--static-prior",
                "--k",
                "2",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d_k2 = json.loads(proc_k2.stdout)
        self.assertTrue(any("exceed K=2" in w for w in d_k2["warnings"]))

        # P3-f: verify_mask_additivity raises EstimatorError (not bare ValueError) on OOB mask string
        norm_ok = esm.normalize_sensitivity_data(_make_platos_key_fixture(10))
        with self.assertRaises(esm.EstimatorError):
            esm.verify_mask_additivity(norm_ok, [{"name": "oob", "mask": "0-12", "measured_kl": 0.01}])

        # P3-f: dynamic key-zone baseline name reflects custom key_zone
        ek_custom = esm.solve_exact_k(norm_ok, 4, key_zone=(0.20, 0.40))
        self.assertEqual(ek_custom["baselines"]["platos_key"]["name"], "platos_key_20_40")

    def test_headroom_gate_flags_low_kl_headroom_and_passes_meaningful_gain(self):
        # Low baseline KL (e.g., 0.0058 nats, max achievable gain 0.0007 nats) -> skip_low_headroom
        low_gate = esm.evaluate_headroom_gate(
            {"measured_all_quant_kl": 0.00583, "anchor_kl": 0.00583, "sum_loo_delta_kl": 0.0007},
            exact_k={"optimal": {"predicted_kl_saved": 0.00065}},
        )
        self.assertEqual(low_gate["recommended_action"], "skip_low_headroom")
        self.assertIn("0.005830", low_gate["reason"])
        self.assertIn("0.000650", low_gate["reason"])

        # High baseline KL with tiny achievable gain (<0.002) -> skip_low_headroom
        tiny_gain = esm.evaluate_headroom_gate(
            {"measured_all_quant_kl": 0.015, "anchor_kl": 0.015, "sum_loo_delta_kl": 0.0012},
            exact_k={"optimal": {"predicted_kl_saved": 0.0011}},
        )
        self.assertEqual(tiny_gain["recommended_action"], "skip_low_headroom")

        # Meaningful headroom (e.g., Qwen4 FP8: 0.0206 baseline, 0.0042 gain) -> proceed
        go_gate = esm.evaluate_headroom_gate(
            {"measured_all_quant_kl": 0.02061, "anchor_kl": 0.02061, "sum_loo_delta_kl": 0.018},
            exact_k={"optimal": {"predicted_kl_saved": 0.00421}},
        )
        self.assertEqual(go_gate["recommended_action"], "proceed")


if __name__ == "__main__":
    unittest.main()
