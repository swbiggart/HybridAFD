# SPDX-License-Identifier: Apache-2.0
"""Local-only report projections and fixed-cell Horizon invariants."""
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from cli import horizon_tui as horizon
from cli.errors import HybridAFDError
from cli.main import build_parser
from cli.plan_cmd import format_plan_human, format_plan_interactive, render_plan_horizon, run_plan_cmd
from cli.plan_overlay import layout_plan_overlay
from cli.plan_reports import SPEED_AXES
from cli.schemas import FINALIST_DECK_SCHEMA, QUANT_QUALITY_REPORT_SCHEMA


def _report():
    def point(name, kl, c1, c8, prefill):
        return dict(slug=name, quant_cuda="q", quant_mac="q", local_layers=1 if name == "floor" else 3, local_mask=None,
                    speed=dict(zip(SPEED_AXES, [c1, c8, prefill])),
                    speed_evidence=dict(basis="example", source="projected", receipt_id=None),
                    overall=dict(mean_kl_coarsened_lb=kl, mean_kl_imputed=9, effective_prompt_clusters=2),
                    kl_bootstrap_95ci=dict(ci_lo=kl/2, ci_hi=2*kl), exercised=dict(int8_prefill=False))
    rows = [point("base", 0, 50, 100, 300), point("floor", .01, 48, 101, None),
            point("quick", .02, 70, 90, 350), point("twin", .02, 80, 132, 400)]
    rows[-1].update(twin_of="quick", fidelity_status="unmeasured")
    return dict(schema=QUANT_QUALITY_REPORT_SCHEMA, synthetic=True, publishable=False, candidates=rows,
                model="example", base_slug="base", floor_slug="floor", corpus_sha256="d"*64,
                kl_method="coarsened_dpi_lower_bound_primary_with_imputed_diagnostic",
                holm_family=dict(id="s1", m=3, scope="planned pairs"),
                pairwise_kl_tests=[dict(a="quick", b="floor", a_wins=2, b_wins=0, ties=0, p_raw=.5,
                                        p_holm=1, verdict="no_call")],
                fidelity_pareto=dict(frontier=["twin"]), base_path="/ignored", recommendation="twin")


def _deck(pending=False):
    data = dict(family_id="final", family_m=2, conclusion="inconclusive", inconclusive_reason="family_incomplete",
                n_expected=10, n_paired=None, score=None, vs_base=None, p_holm=None, delta_pp=None,
                delta_ci95_pp=None, wilson95=None, test_verdict="holm_pending")
    ref = None
    if not pending:
        data.update(n=10, n_paired=10, score=.6, passes=6, vs_base=dict(base_only=1, cand_only=1, mcnemar_p_raw=1),
                    p_holm=1, delta_pp=0, delta_ci95_pp=[-48.93790185319651, 48.93790185319651], wilson95=[.31, .83], test_verdict="no_call",
                    item_ids_sha256="f"*64, inconclusive_reason="repeat_drift", noninferiority="inconclusive")
        ref = dict(status="discordant_reference", n=10, base_only=1, repeat_only=0, delta_pp=-10,
                   delta_ci95_pp=[-49.06361059554523, 35.354790042829684], mcnemar_p_raw=1)
    return dict(schema=FINALIST_DECK_SCHEMA, synthetic=True, publishable=False, base_slug="base", reference_repeat="repeat",
                run_id="example", holm_family=dict(id="final", m=2, scope="planned suites", eliminated_hypotheses=1),
                status="pending" if pending else "complete", conclusion="inconclusive", recommendation=None,
                method="paired_discordant_cp_rectangle_95", test="mcnemar_exact", references=dict(task=ref),
                finalists=dict(quick=dict(task=data)), eliminated=["other"])


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name)/"artifact.json"
        self.parser = build_parser()

    def read(self, doc, *options):
        self.file.write_text(json.dumps(doc))
        flag = "--finalists" if "finalists" in doc else "--fidelity-report"
        return run_plan_cmd(self.parser.parse_args(["plan", flag, str(self.file), *options]))

    def test_axis_specific_frontiers_are_separate_from_selection(self):
        opts = "--vram 32 --mac-ram 96".split()
        original = run_plan_cmd(self.parser.parse_args(["plan", *opts]))
        ids = set()
        for axis, fastest in zip(SPEED_AXES, ("quick", "floor", "quick")):
            result = self.read(_report(), "--speed-metric", axis, *opts)
            ids.add(result["plan_decision"]["request_id"])
            self.assertEqual(result["selected"], original["selected"])
            self.assertNotIn("pareto", result)
            view = result["fidelity_pareto"]
            self.assertEqual(view["frontier"], ["base", fastest])
            self.assertIsNone(view["recommendation"])
            self.assertEqual(view["excluded"]["twin"], "unexercised_twin")
            self.assertEqual(view["highest_fidelity"], "base")
            if axis == SPEED_AXES[-1]:
                self.assertEqual(view["excluded"]["floor"], "missing_speed")
            self.assertNotIn("/ignored", json.dumps(result))
        self.assertEqual(len(ids), 3)
        report = _report()
        report["candidates"][1]["speed_evidence"] = dict(source="measured", receipt_id="absent")
        view = self.read(report)["fidelity_pareto"]
        self.assertEqual(view["excluded"]["floor"], "unverified_speed")
        self.assertNotIn("measured", [p["source"] for p in view["points"]])
        report.update(synthetic=False, model_revision="rev")
        view = self.read(report)["fidelity_pareto"]
        self.assertFalse(view["points"])
        self.assertIsNone(view["fastest"])

    def test_final_and_pending_decks_preserve_producer_states(self):
        for pending in (True, False):
            doc = _deck(pending)
            out = self.read(doc)
            self.assertEqual(out["plan_decision"]["basis"], "report_only")
            deck = out["finalist_deck"]
            self.assertEqual(deck["holm_family"]["m"], 2)
            self.assertEqual(deck["completed_comparisons"], int(not pending))
            self.assertEqual(deck["finalists"]["quick"], doc["finalists"]["quick"])
            self.assertIsNone(deck["recommendation"])
            human = format_plan_interactive(out, stream=io.StringIO())
            self.assertIn("pending" if pending else "reference drift", human)
            if pending:
                self.assertNotIn("0.0%", human)

    def test_report_aliases_share_the_original_family_and_paired_difference(self):
        doc = _report()
        doc["model_id"] = "org/" + doc.pop("model")
        pair = doc["pairwise_kl_tests"][0]
        pair.update(sign_p_value=pair.pop("p_raw"), sign_p_holm=pair.pop("p_holm"),
                    prompt_equal_delta_kl=-.002, prompt_equal_ci_lo=-.01, prompt_equal_ci_hi=.001)
        data = self.read(doc)["fidelity_pareto"]
        self.assertEqual(data["holm_family"], doc["holm_family"])
        stored, = data["pairwise_kl_tests"]
        self.assertEqual(stored["delta_prompt_eq_ci95"], [-.01, .001])
        self.assertEqual(stored["p_holm"], pair["sign_p_holm"])
        doc["candidates"][0]["synthetic"] = False
        with self.assertRaises(HybridAFDError):
            self.read(doc)

    def test_design_effects_can_be_shown_before_any_scores_exist(self):
        doc = _deck(True)
        row = doc["finalists"]["quick"]["task"]
        row["mde_pp"] = dict(psi_10=8, psi_15=None, comparisons=2, alpha=.05, power=.8)
        out = self.read(doc)
        for frame in (render_plan_horizon(out, output_format="plain"), format_plan_human(out)):
            self.assertIn("8.0/—", frame)
            self.assertIn("2 comparisons", frame)
            self.assertIn("power 0.8", frame)
            self.assertNotIn("0.0%", frame)
        row["mde_pp"]["comparisons"] = False
        with self.assertRaises(HybridAFDError):
            self.read(doc)

    def test_only_bounded_regular_inputs(self):
        args = self.parser.parse_args(["plan", "--finalists", str(self.file)])
        with self.file.open("wb") as f:
            f.truncate((8 << 20) + 1)
        with self.assertRaises(HybridAFDError):
            run_plan_cmd(args)
        self.file.unlink()
        target = self.file.with_name("linked.json")
        target.write_text(json.dumps(_deck()))
        self.file.symlink_to(target)
        with self.assertRaises(HybridAFDError):
            run_plan_cmd(args)

    def test_exact_probabilities_original_family_and_direction(self):
        doc = _deck()
        row = doc["finalists"]["quick"]["task"]
        row.update(score=1, passes=10, delta_pp=100, delta_ci95_pp=[29.039002429643197, 100], wilson95=[.7, 1],
                   vs_base=dict(base_only=0, cand_only=10, mcnemar_p_raw=1/512),
                   test_verdict="clears_holm", conclusion="improvement", p_holm=1/256,
                   inconclusive_reason=None)
        doc["references"]["task"].update(status="observed", base_only=0, delta_pp=0,
                                          delta_ci95_pp=[-35.4804987851784, 35.4804987851784])
        self.assertEqual(self.read(doc)["finalist_deck"]["finalists"]["quick"]["task"]["p_holm"], 1/256)
        for mutation in [
            dict(p_holm=1/512), dict(p_holm=1), dict(conclusion="regression"),
            dict(vs_base=dict(row["vs_base"], mcnemar_p_raw=1e-9)),
            dict(delta_ci95_pp=[99, 100]), dict(delta_ci95_pp=[100, 100]),
            dict(delta_ci95_pp=[-5, 100]), dict(delta_ci95_pp=[-30, -20]),
            dict(noninferiority="inferior", margin_pp=3),
        ]:
            bad = dict(doc, finalists={"quick": {"task": dict(row, **mutation)}})
            with self.subTest(change=mutation), self.assertRaises(HybridAFDError):
                self.read(bad)
        tampered = copy.deepcopy(doc)
        tampered["references"]["task"]["delta_ci95_pp"] = [0, 0]
        with self.assertRaises(HybridAFDError):
            self.read(tampered)
        doc["references"]["task"].update(repeat_only=1, delta_pp=10)
        with self.assertRaises(HybridAFDError):
            self.read(doc)

    def test_bad_artifacts_and_duplicate_keys_fail_closed(self):
        report = _report()
        bad_pair = copy.deepcopy(report)
        bad_pair["pairwise_kl_tests"][0]["a"] = "base"
        deck = _deck()
        row = deck["finalists"]["quick"]["task"]
        for doc in [dict(report, schema="unsupported"), dict(report, publishable=True), bad_pair,
                    dict(report, model_id="other"), dict(deck, completed_comparisons=2),
                    dict(deck, references={"task": dict(deck["references"]["task"], base_only=7, delta_pp=-70)}),
                    dict(report, candidates=report["candidates"]*2), dict(report, model="bad\x1b"),
                    dict(report, candidates=[dict(report["candidates"][0], model="other")]),
                    dict(report, base_slug="absent"), dict(deck, reference_repeat="base"),
                    dict(deck, holm_family=dict(deck["holm_family"], m=1)),
                    *(dict(deck, finalists={"quick": {"task": dict(row, **extra)}}) for extra in (
                        {"p_holm": 2}, {"score": True}, {"n_paired": 9}, {"family_m": 1},
                        {"wilson95": [1, 0]}, {"item_ids_sha256": "wrong"}, {"conclusion": "higher"}))]:
            with self.assertRaises(HybridAFDError) as raised:
                self.read(doc)
            self.assertEqual(raised.exception.code, "ERR_CONFIG_NOT_FOUND")
        for raw in (b'{"a":1,"a":2}', b'{"a":1e400}', b'{"n":NaN}', b'[]', b'\xff', b'['*3000):
            self.file.write_bytes(raw)
            with self.assertRaises(HybridAFDError):
                run_plan_cmd(self.parser.parse_args(["plan", "--finalists", str(self.file)]))
        for flags in (["--speed-metric", SPEED_AXES[0]], ["--fidelity-report", "x", "--finalists", "y"]):
            with self.assertRaises(HybridAFDError) as raised:
                run_plan_cmd(self.parser.parse_args(["plan", *flags]))
            self.assertEqual(raised.exception.code, "ERR_INVALID_ARGS")

    def test_fixed_grid_no_color_svg_and_plain(self):
        deck = _deck()
        profiles = _report()
        deck.update(profiles={r["slug"]: r for r in profiles["candidates"][:3]}, floor_slug="floor")
        cases = [self.read(_report(), "--speed-metric", axis) for axis in SPEED_AXES]
        cases += [self.read(deck), self.read(_deck(True))]
        for payload in cases:
            for focus in ("quick", "twin"):
                audit = horizon.audit_canvas(layout_plan_overlay(payload, focus=focus))
                self.assertTrue(audit["ok"], audit)
                plain = render_plan_horizon(payload, output_format="plain", focus=focus)
                lines = plain.splitlines()
                self.assertEqual([len(line) for line in lines], [96]*22)
                for y in (0, 2, 20):
                    self.assertIn("SYNTH", lines[y])
                self.assertIn("inconclusive", lines[20])
                for theme in ("light", "dark"):
                    ansi = render_plan_horizon(payload, color_mode="truecolor", theme=theme, focus=focus)
                    self.assertEqual(horizon.ANSI_RE.sub("", ansi), plain)
                    svg = render_plan_horizon(payload, theme=theme, output_format="svg", focus=focus)
                    self.assertTrue(ET.fromstring(svg).tag.endswith("svg"))
                with patch.dict(os.environ, {"NO_COLOR": "1"}):
                    self.assertEqual(render_plan_horizon(payload, color_mode="truecolor", focus=focus), plain)
                self.assertEqual(render_plan_horizon(payload, width=72), format_plan_human(payload))
