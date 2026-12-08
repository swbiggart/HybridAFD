# SPDX-License-Identifier: Apache-2.0
"""BYO-eval Pareto ranking tests exercising `fabrictune.pareto` against synthetic fixtures."""
from __future__ import annotations

import datetime
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fabrictune.pareto import (
    compute_2d_pareto_frontier,
    compute_saturating_utility,
    load_intelligence_registry,
    recommend_pareto,
)

SYNTHETIC_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "synthetic_intelligence.json"


class TestParetoRanking(unittest.TestCase):
    def _synthetic_candidates(self) -> list[dict[str, Any]]:
        return [
            {
                "repo_id": "synthetic/model-mid",
                "model_id": "mid-bf16",
                "quant": "BF16",
                "quality_tier": "tier_a",
                "active_c1_tok_s": 113.5,
                "active_c1_band_pct": 12.0,
                "max_context_tokens": 1048576,
            },
            {
                "repo_id": "synthetic/model-mid",
                "model_id": "mid-fp8",
                "quant": "FP8",
                "quality_tier": "tier_b",
                "active_c1_tok_s": 125.0,
                "active_c1_band_pct": 12.0,
                "max_context_tokens": 1048576,
            },
            {
                "repo_id": "synthetic/model-large",
                "model_id": "large-mxfp4",
                "quant": "MXFP4",
                "quality_tier": "tier_c",
                "active_c1_tok_s": 94.9,
                "active_c1_band_pct": 18.0,
                "max_context_tokens": 131072,
            },
            {
                "repo_id": "synthetic/model-small",
                "model_id": "small-nvfp4",
                "quant": "NVFP4",
                "quality_tier": "tier_c",
                "active_c1_tok_s": 27.9,
                "active_c1_band_pct": 12.0,
                "max_context_tokens": 1048576,
            },
            {
                "repo_id": "synthetic/model-unranked",
                "model_id": "unranked-nvfp4",
                "quant": "NVFP4",
                "quality_tier": "tier_c",
                "active_c1_tok_s": 55.0,
                "active_c1_band_pct": 12.0,
                "max_context_tokens": 1048576,
            },
        ]

    def test_recommend_pareto_fails_closed_without_user_supplied_intelligence(self) -> None:
        cands = self._synthetic_candidates()
        with self.assertRaises(ValueError) as ctx:
            recommend_pareto(cands, goal="pareto")
        self.assertIn("zero bundled", str(ctx.exception).lower())

    def test_pareto_saturating_utility_step0_floors_and_explicit_file(self) -> None:
        # Check exact saturating curve arithmetic
        sn_fast, _ = compute_saturating_utility(25.0, 113.5, workload_profile="interactive")
        sn_mid, _ = compute_saturating_utility(32.0, 27.9, workload_profile="interactive")
        self.assertAlmostEqual(sn_fast, 1.0, places=6)
        self.assertAlmostEqual(sn_mid, 0.6301, places=3)

        cands = self._synthetic_candidates()
        res_int = recommend_pareto(
            cands,
            goal="balanced_iq",
            workload_profile="interactive",
            intelligence_file=SYNTHETIC_FIXTURE,
        )
        self.assertTrue(res_int["ok"])
        # synthetic/model-large (IQ=32, 94.9 tok/s) beats synthetic/model-mid (IQ=25, 113.5 tok/s) on balanced_iq
        self.assertEqual(res_int["winner"]["model_id"], "large-mxfp4")
        # Step 0 chose mid-bf16 over mid-fp8 (>= 75% speed)
        ranked_ids = [c["model_id"] for c in res_int["ranked_candidates"]]
        self.assertIn("mid-bf16", ranked_ids)
        self.assertNotIn("mid-fp8", ranked_ids)
        # Unranked model is cleanly surfaced in unranked[]
        self.assertEqual([u["model_id"] for u in res_int["unranked"]], ["unranked-nvfp4"])

        # Passing preloaded dict `registry=` yields identical ranking
        reg = load_intelligence_registry(SYNTHETIC_FIXTURE)
        res_dict = recommend_pareto(cands, goal="balanced_iq", workload_profile="interactive", registry=reg)
        self.assertEqual(res_dict["winner"]["model_id"], res_int["winner"]["model_id"])

        # Under coding profile (40 tok/s floor), small-nvfp4 at 27.9 tok/s is excluded
        res_code = recommend_pareto(cands, goal="pareto", workload_profile="coding", registry=reg)
        self.assertTrue(res_code["ok"])
        self.assertNotIn("small-nvfp4", [c["model_id"] for c in res_code["ranked_candidates"]])

        # Empty feasible set -> structured ERR_NO_FEASIBLE_CANDIDATE with top 3 near-misses
        res_empty = recommend_pareto(cands, goal="pareto", min_tok_s=500.0, registry=reg)
        self.assertFalse(res_empty["ok"])
        self.assertEqual(res_empty["code"], "ERR_NO_FEASIBLE_CANDIDATE")
        self.assertGreaterEqual(len(res_empty["near_misses"]), 1)

        # Conservative lower_band vs point floor mode
        # 22.0 * (1 - 0.12) = 19.36 < 20.0 (fails lower_band, passes point)
        border_cand = [
            {
                "repo_id": "synthetic/model-small",
                "model_id": "small-border",
                "quant": "NVFP4",
                "quality_tier": "tier_c",
                "active_c1_tok_s": 22.0,
                "active_c1_band_pct": 12.0,
                "max_context_tokens": 65536,
            }
        ]
        self.assertFalse(recommend_pareto(border_cand, floor_mode="lower_band", registry=reg)["ok"])
        self.assertTrue(recommend_pareto(border_cand, floor_mode="point", registry=reg)["ok"])

        # 2D Pareto frontier exactness
        pts = [
            {"model_id": "a", "effective_iq": 30.0, "active_c1_tok_s": 50.0},
            {"model_id": "b", "effective_iq": 28.0, "active_c1_tok_s": 40.0},  # dominated by a
            {"model_id": "c", "effective_iq": 25.0, "active_c1_tok_s": 90.0},
        ]
        fr = compute_2d_pareto_frontier(pts)
        self.assertEqual([x["model_id"] for x in fr], ["a", "c"])

        # Staleness warning when > 180 days old
        future = datetime.datetime(2028, 1, 1, tzinfo=datetime.timezone.utc)
        res_stale = recommend_pareto(cands, goal="pareto", registry=reg, now_utc=future)
        self.assertGreaterEqual(len(res_stale["staleness_warnings"]), 1)

        # Standalone user-supplied BYO-eval JSON file works end-to-end
        with tempfile.TemporaryDirectory() as td:
            user_path = Path(td) / "user_evals.json"
            user_path.write_text(
                json.dumps(
                    {
                        "schema": "fabrictune.model_intelligence.v1",
                        "updated_at_utc": "2026-12-05T15:50:00Z",
                        "staleness_days": 180,
                        "domains": {
                            "composite": {
                                "source_id": "user_custom_eval_v1",
                                "scale_id": "user_0_100",
                            }
                        },
                        "models": {
                            "synthetic/custom-model": {
                                "display_name": "Synthetic Custom",
                                "status": "ranked",
                                "reference_quant": "BF16",
                                "source_id": "user_custom_eval_v1",
                                "scale_id": "user_0_100",
                                "source_url": "https://example.invalid/evals/custom",
                                "benchmark_date_utc": "2026-12-01T00:00:00Z",
                                "retrieved_at_utc": "2026-12-05T15:35:00Z",
                                "license_note": "User BYO-eval test fixture",
                                "scores": {"composite": 45.0, "coding": None, "reasoning": None},
                                "retention": {
                                    "BF16": {
                                        "factor": 1.0,
                                        "retention_source": "cited_eval",
                                        "source_url": "https://example.invalid/evals/custom",
                                        "benchmark_date_utc": "2026-12-01T00:00:00Z",
                                    }
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            ov_res = recommend_pareto(
                [
                    {
                        "repo_id": "synthetic/custom-model",
                        "model_id": "custom",
                        "quant": "BF16",
                        "quality_tier": "tier_a",
                        "active_c1_tok_s": 60.0,
                        "active_c1_band_pct": 12.0,
                        "max_context_tokens": 65536,
                    }
                ],
                goal="intelligence",
                intelligence_file=user_path,
            )
            self.assertTrue(ov_res["ok"])
            self.assertEqual(ov_res["winner"]["effective_iq"], 45.0)


if __name__ == "__main__":
    unittest.main()
