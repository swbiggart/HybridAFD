# SPDX-License-Identifier: Apache-2.0
"""BYO-eval citation completeness, single-scale consistency & staleness tests for `fabrictune.model_intelligence.v1`."""
from __future__ import annotations

import copy
import datetime
import unittest
from pathlib import Path

from fabrictune.pareto import (
    check_intelligence_staleness,
    load_intelligence_registry,
    resolve_effective_iq,
)
from fabrictune.schemas import MODEL_INTELLIGENCE_SCHEMA, validate_model_intelligence

SYNTHETIC_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "synthetic_intelligence.json"


class TestIntelligenceRegistry(unittest.TestCase):
    def test_requires_explicit_user_supplied_registry_zero_bundled_scores(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            load_intelligence_registry(None)
        msg = str(ctx.exception).lower()
        self.assertIn("zero bundled", msg)
        self.assertIn("explicit", msg)

        with self.assertRaises(FileNotFoundError):
            load_intelligence_registry("/nonexistent/path/to/user_intelligence.json")

        with self.assertRaises(TypeError):
            load_intelligence_registry(12345)  # type: ignore[arg-type]

    def test_synthetic_fixture_passes_strict_schema_and_single_scale_rules(self) -> None:
        reg = load_intelligence_registry(SYNTHETIC_FIXTURE)
        self.assertEqual(reg["schema"], MODEL_INTELLIGENCE_SCHEMA)
        self.assertEqual(validate_model_intelligence(reg), [])

        # Also accepts explicit dict input directly
        reg_from_dict = load_intelligence_registry(reg)
        self.assertEqual(reg_from_dict, reg)

        comp_dom = reg["domains"]["composite"]
        models = reg["models"]
        for expected_repo in (
            "synthetic/model-large",
            "synthetic/model-mid",
            "synthetic/model-small",
            "synthetic/model-unranked",
        ):
            self.assertIn(expected_repo, models)

        # Every ranked model MUST share exact canonical composite source_id & scale_id
        for repo_id, entry in models.items():
            ref_q = entry["reference_quant"]
            self.assertEqual(entry["retention"][ref_q]["factor"], 1.0, f"{repo_id} reference_quant retention != 1.0")
            if entry["status"] == "ranked":
                self.assertEqual(entry["source_id"], comp_dom["source_id"])
                self.assertEqual(entry["scale_id"], comp_dom["scale_id"])
                # Zero double-penalization at reference_quant
                eff = resolve_effective_iq(repo_id, ref_q, "tier_c", reg)
                self.assertTrue(eff["ranked"])
                self.assertEqual(eff["effective_iq"], entry["scores"]["composite"])
            else:
                self.assertTrue(entry.get("unranked_reason"))
                eff = resolve_effective_iq(repo_id, ref_q, "tier_c", reg)
                self.assertFalse(eff["ranked"])

    def test_rejects_mixed_scales_and_incomplete_citations(self) -> None:
        reg = load_intelligence_registry(SYNTHETIC_FIXTURE)

        mixed = copy.deepcopy(reg)
        mixed["models"]["synthetic/model-mid"]["source_id"] = "different_eval_v2"
        self.assertTrue(validate_model_intelligence(mixed))
        with self.assertRaises(ValueError):
            load_intelligence_registry(mixed)

        missing_url = copy.deepcopy(reg)
        missing_url["models"]["synthetic/model-mid"]["source_url"] = ""
        self.assertTrue(validate_model_intelligence(missing_url))

        bad_cited_ret = copy.deepcopy(reg)
        bad_cited_ret["models"]["synthetic/model-mid"]["retention"]["FP8"] = {
            "factor": 0.995,
            "retention_source": "cited_eval",
        }
        self.assertTrue(validate_model_intelligence(bad_cited_ret))

        # Non-numeric retention factor must return a validation error (never raise ValueError/TypeError)
        bad_factor = copy.deepcopy(reg)
        bad_factor["models"]["synthetic/model-mid"]["retention"]["BF16"]["factor"] = "not-a-number"
        errs_factor = validate_model_intelligence(bad_factor)
        self.assertTrue(errs_factor)

        # Strictly 2-value retention_source ("cited_eval" | "heuristic_default")
        bad_rsrc = copy.deepcopy(reg)
        bad_rsrc["models"]["synthetic/model-mid"]["retention"]["BF16"]["retention_source"] = "reference_exact"
        self.assertTrue(validate_model_intelligence(bad_rsrc))

    def test_staleness_check_180_days(self) -> None:
        reg = load_intelligence_registry(SYNTHETIC_FIXTURE)
        fresh_now = datetime.datetime(2026, 12, 6, 0, 0, 0, tzinfo=datetime.timezone.utc)
        self.assertEqual(check_intelligence_staleness(reg, now_utc=fresh_now), [])

        stale_now = datetime.datetime(2027, 7, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
        warns = check_intelligence_staleness(reg, now_utc=stale_now)
        self.assertEqual(len(warns), len(reg["models"]))


if __name__ == "__main__":
    unittest.main()
