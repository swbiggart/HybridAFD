#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 1 stdlib quant fidelity (coarsened KL LB, PPL, sign test + Holm, Pareto) evaluator."""
from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from bench import quant_quality_eval as qqe


class TestQuantQualityEval(unittest.TestCase):
    def test_offline_producers_have_no_cli_runtime_dependency(self) -> None:
        import subprocess
        import sys

        source = """import sys
sys.path.insert(0, sys.argv[1])
from bench import eval_stream, quant_quality_eval
if len(sys.argv) > 2:
    from lab.eval_finalists import run_finalist_evals
if any(key == 'cli' or key.startswith('cli.') for key in sys.modules):
    raise AssertionError('offline evaluation imported the CLI')
"""
        root = Path(__file__).resolve().parents[1]
        extra = ["lab"] if (root / "lab/eval_finalists/run_finalist_evals.py").is_file() else []
        subprocess.run([sys.executable, "-IBS", "-c", source, str(root), *extra], check=True, timeout=15)

    def test_coarsened_kl_lb_identity_and_alignment(self) -> None:
        step = {
            "token": "10",
            "prompt_token": "10",
            "logprob": math.log(0.6),
            "prompt_logprob": math.log(0.6),
            "top_logprobs": {"10": math.log(0.6), "20": math.log(0.25), "30": math.log(0.10)},
        }
        same = qqe.compute_position_metrics(step, step)
        self.assertIsNotNone(same)
        assert same is not None
        self.assertAlmostEqual(same["kl_coarsened_lb_nats"], 0.0, places=9)
        self.assertAlmostEqual(same["kl_imputed_nats"], 0.0, places=9)
        self.assertAlmostEqual(same["kl_nats"], 0.0, places=9)
        self.assertTrue(same["top1_agree"])
        self.assertTrue(same["top5_agree"])
        self.assertAlmostEqual(same["delta_nll"], 0.0, places=9)

        # Shifted quant distribution where token 10 drops below 20, token 30 falls out of top-K,
        # and quant has quant-only token 99 (mass 0.10) which MUST stay inside the complement bin!
        # Shared support S = {"10", "20"}:
        #   p_b(10)=0.60, p_b(20)=0.25, p_b(C)=0.15
        #   p_q(10)=0.30, p_q(20)=0.50, p_q(C)=0.20 (= 0.10 quant-only "99" + 0.10 tail)
        shifted = {
            "token": "10",
            "prompt_token": "10",
            "logprob": math.log(0.30),
            "prompt_logprob": math.log(0.30),
            "top_logprobs": {"20": math.log(0.50), "10": math.log(0.30), "99": math.log(0.10)},
        }
        expected_lb = (
            0.60 * math.log(0.60 / 0.30)
            + 0.25 * math.log(0.25 / 0.50)
            + 0.15 * math.log(0.15 / 0.20)
        )
        diff = qqe.compute_position_metrics(step, shifted)
        self.assertIsNotNone(diff)
        assert diff is not None
        self.assertAlmostEqual(diff["kl_coarsened_lb_nats"], expected_lb, places=9)
        self.assertEqual(diff["kl_nats"], diff["kl_coarsened_lb_nats"])
        self.assertLessEqual(diff["kl_coarsened_lb_nats"], diff["kl_imputed_nats"])
        self.assertFalse(diff["top1_agree"])
        self.assertTrue(diff["top5_agree"])
        self.assertEqual(diff["missing_from_quant_topk"], 1)
        self.assertEqual(diff["shared_support_size"], 2)
        self.assertAlmostEqual(diff["delta_nll"], -math.log(0.30) - (-math.log(0.6)), places=6)

        # Explicit prompt_token mismatch must return None (rejected as misaligned)
        misaligned = dict(shifted, prompt_token="999")
        self.assertIsNone(qqe.compute_position_metrics(step, misaligned))

        # Verify glm53 fallback: when prompt_logprob is absent and logprob holds argmax,
        # first key of top_logprobs (true prompt token) is used for NLL when identical across base & quant.
        b_glm = {"token": "20", "logprob": math.log(0.5), "top_logprobs": {"419": math.log(0.05), "20": math.log(0.5)}}
        q_glm = {"token": "20", "logprob": math.log(0.5), "top_logprobs": {"419": math.log(0.025), "20": math.log(0.5)}}
        m_glm = qqe.compute_position_metrics(b_glm, q_glm)
        assert m_glm is not None
        self.assertAlmostEqual(m_glm["base_nll"], -math.log(0.05), places=6)
        self.assertAlmostEqual(m_glm["quant_nll"], -math.log(0.025), places=6)

    def test_sign_test_holm_and_effective_clusters(self) -> None:
        # Kish N_eff with one dominant prompt (586 tokens) + 12 short prompts (23 tokens each) ≈ 2.1
        weights = [586] + [23] * 12
        n_eff = qqe.effective_cluster_count(weights)
        self.assertGreater(n_eff, 1.9)
        self.assertLess(n_eff, 2.3)

        # Exact binomial sign test: 9 vs 4 (13 prompts) -> p = 0.266846 (not significant!)
        self.assertAlmostEqual(qqe.exact_sign_test_pvalue(9, 4), 0.266846, places=5)
        # 8 vs 0 -> 2 * 0.5^8 = 0.0078125
        self.assertAlmostEqual(qqe.exact_sign_test_pvalue(8, 0), 0.007812, places=5)

        # Holm-Bonferroni preserves input order and enforces step-down monotonicity
        adj = qqe.holm_bonferroni_adjust([0.04, 0.005, 0.03, 0.50])
        # Sorted: idx1=0.005 (*4=0.020), idx2=0.03 (*3=0.090), idx0=0.04 (*2=0.08->0.090), idx3=0.50 (*1=0.50)
        self.assertAlmostEqual(adj[1], 0.02, places=6)
        self.assertAlmostEqual(adj[2], 0.09, places=6)
        self.assertAlmostEqual(adj[0], 0.09, places=6)
        self.assertAlmostEqual(adj[3], 0.50, places=6)

    def test_perplexity_holm_sign_test_alignment_and_pareto(self) -> None:
        # Construct 8 prompts (8-0 wins -> raw p=0.00781, Holm over 3 pairs -> p=0.0234 < 0.05)
        # Include 1 misaligned token on prompt 0 to verify dropped/misaligned tracking.
        base_prompts: dict[str, Any] = {}
        good_prompts: dict[str, Any] = {}
        bad_prompts: dict[str, Any] = {}
        for i in range(8):
            pname = f"code_p{i}" if i < 4 else f"math_p{i}"
            b_steps = []
            g_steps = []
            x_steps = []
            for t in range(10):
                b_steps.append({
                    "token": "1",
                    "prompt_token": "1",
                    "prompt_logprob": math.log(0.5),
                    "top_logprobs": {"1": math.log(0.5), "2": math.log(0.3), "3": math.log(0.15)},
                })
                g_steps.append({
                    "token": "1",
                    "prompt_token": "1" if not (i == 0 and t == 9) else "999",
                    "prompt_logprob": math.log(0.48),
                    "top_logprobs": {"1": math.log(0.48), "2": math.log(0.31), "3": math.log(0.16)},
                })
                x_steps.append({
                    "token": "1",
                    "prompt_token": "1",
                    "prompt_logprob": math.log(0.20),
                    "top_logprobs": {"2": math.log(0.55), "1": math.log(0.20), "3": math.log(0.15)},
                })
            base_prompts[pname] = {"domain": "code" if i < 4 else "math", "regime": "short", "steps": b_steps}
            good_prompts[pname] = {"domain": "code" if i < 4 else "math", "regime": "short", "steps": g_steps}
            bad_prompts[pname] = {"domain": "code" if i < 4 else "math", "regime": "short", "steps": x_steps}

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_base = tdp / "base.json"
            p_good = tdp / "good.json"
            p_bad = tdp / "bad.json"
            p_base.write_text(json.dumps({
                "schema": qqe.CAPTURE_SCHEMA,
                "slug": "fp8_k12",
                "run_spec": {"slug": "fp8_k12", "rtx_quant": "fp8", "remote_quant": "fp8", "local_layers": 12},
                "c1": {"pooled_tok_s": 60.0},
                "prompts": base_prompts,
            }))
            p_good.write_text(json.dumps({
                "schema": qqe.CAPTURE_SCHEMA,
                "slug": "fp8_nvfp4_k12",
                "run_spec": {"slug": "fp8_nvfp4_k12", "rtx_quant": "fp8", "remote_quant": "nvfp4", "allow_mixed": True, "local_layers": 12},
                "c1": {"pooled_tok_s": 74.0},
                "prompts": good_prompts,
            }))
            p_bad.write_text(json.dumps({
                "schema": qqe.CAPTURE_SCHEMA,
                "slug": "fp8_k3",
                "run_spec": {"slug": "fp8_k3", "rtx_quant": "fp8", "remote_quant": "fp8", "local_layers": 3},
                "c1": {"pooled_tok_s": 55.0},
                "prompts": bad_prompts,
            }))

            report = qqe.compare_captures(p_base, [p_good, p_bad], n_boot=500, seed=42)
            by_slug = {c["slug"]: c for c in report["candidates"]}

            # Exact PPL check: exp(-ln(0.5)) == 2.0, exp(-ln(0.20)) == 5.0
            self.assertAlmostEqual(by_slug["fp8_k12"]["overall"]["base_ppl"], 2.0, places=3)
            self.assertAlmostEqual(by_slug["fp8_k12"]["overall"]["mean_kl"], 0.0, places=6)
            self.assertAlmostEqual(by_slug["fp8_k3"]["overall"]["quant_ppl"], 5.0, places=3)
            self.assertAlmostEqual(by_slug["fp8_k3"]["overall"]["delta_ppl"], 3.0, places=3)
            self.assertAlmostEqual(by_slug["fp8_k3"]["overall"]["top1_agreement_pct"], 0.0, places=2)
            self.assertAlmostEqual(by_slug["fp8_k3"]["overall"]["top5_agreement_pct"], 100.0, places=2)
            self.assertAlmostEqual(by_slug["fp8_nvfp4_k12"]["overall"]["top1_agreement_pct"], 100.0, places=2)

            # Alignment tracking caught the 1 misaligned token on fp8_nvfp4_k12
            al = by_slug["fp8_nvfp4_k12"]["alignment"]
            self.assertEqual(al["aligned_positions"], 79)
            self.assertEqual(al["dropped_positions"], 1)
            self.assertEqual(al["misaligned_positions"], 1)
            self.assertIsNotNone(by_slug["fp8_nvfp4_k12"]["overall"]["prompt_equal_mean_kl"])
            self.assertGreater(by_slug["fp8_nvfp4_k12"]["overall"]["effective_prompt_clusters"], 7.9)

            # Tautological base pairs (fp8_k12 vs candidate) must be excluded from pairwise sign tests
            self.assertEqual(len(report["pairwise_kl_tests"]), 1)
            pair = report["pairwise_kl_tests"][0]
            self.assertEqual({pair["a"], pair["b"]}, {"fp8_nvfp4_k12", "fp8_k3"})
            self.assertEqual(pair["a_wins"], 8)
            self.assertEqual(pair["b_wins"], 0)
            self.assertTrue(pair["significant_holm"])
            self.assertNotIn("significant", pair)
            self.assertNotIn("ci_excludes_zero", by_slug["fp8_nvfp4_k12"]["kl_bootstrap_95ci"])
            self.assertLess(pair["sign_p_holm"], 0.05)
            self.assertEqual(pair["significant_winner"], "fp8_nvfp4_k12")

            # Pareto: fp8_k12 (KL=0, 60 tok/s) and fp8_nvfp4_k12 (small KL, 74 tok/s) are on frontier;
            # fp8_k3 (high KL, 55 tok/s) is strictly dominated! Both token-weighted and prompt-equal exposed.
            pareto = report["pareto"]["c1_tok_s"]
            self.assertEqual(pareto["fastest"]["slug"], "fp8_nvfp4_k12")
            self.assertEqual(pareto["highest_fidelity"]["slug"], "fp8_k12")
            self.assertEqual([r["slug"] for r in pareto["frontier"]], ["fp8_k12", "fp8_nvfp4_k12"])
            self.assertEqual([r["slug"] for r in pareto["dominated"]], ["fp8_k3"])
            self.assertIn("c1_tok_s_prompt_equal", report["pareto"])
            self.assertEqual(report["pareto"]["c1_tok_s_prompt_equal"]["kl_metric"], "prompt_equal_mean_kl")

            md = qqe.render_markdown_report(report)
            self.assertIn("2D Speed vs. Fidelity-to-Base Pareto Frontier", md)
            self.assertIn("Holm-Bonferroni", md)
            self.assertNotIn("Highest Intelligence", md)
            self.assertIn("fp8_nvfp4_k12", md)

    def test_different_holes_use_the_same_original_positions(self) -> None:
        def token(p):
            return {"7": {"is_prompt_token": True, "logprob": math.log(p)},
                    "8": {"logprob": math.log(1 - p)}}

        # All observations have the same target token. A positional zip would
        # compare the unmatched heads and falsely report one configuration ahead.
        with tempfile.TemporaryDirectory() as td:
            def write(slug, row):
                path = Path(td) / (slug + ".json")
                steps = qqe.extract_prompt_logprob_steps({"prompt_logprobs": row})
                path.write_text(json.dumps({"schema": qqe.CAPTURE_SCHEMA, "slug": slug,
                                            "prompts": {"repeated": steps}}))
                return path

            ref = write("ref", [None, token(.6), token(.6), token(.6)])
            a = write("a", [None, token(.1), None, token(.6)])
            b = write("b", [None, None, token(.6), token(.6)])
            report = qqe.compare_captures(ref, [a, b])
            pair, = report["pairwise_kl_tests"]
            self.assertEqual((pair["tokens"], pair["prompts"], pair["ties"]), (1, 1, 1))
            self.assertEqual((pair["mean"], pair["prompt_equal_delta_kl"]), (0., 0.))
            self.assertIsNone(pair["ci_lo"])
            self.assertEqual(pair["verdict"], "no_call")
            self.assertEqual(report["candidates"][1]["largest_position"]["position"], 1)
            self.assertEqual(report["candidates"][1]["alignment"]["dropped_positions"], 1)
            c = write("c", [None, token(.1)])
            d = write("d", [None, None, token(.5)])
            report = qqe.compare_captures(ref, [a, c, d])
            self.assertEqual(report["holm_family"]["m"], 3)
            self.assertTrue(all(p["family_m"] == 3 for p in report["pairwise_kl_tests"]))
            self.assertEqual(report["pairwise_kl_tests"][-1]["tokens"], 0)
            with self.assertRaises(ValueError):
                qqe.compare_captures(ref, [a, a])
            with self.assertRaises(ValueError):
                qqe._indexed([{"position": 2}, {"position": 2}])

    def test_glm53_compare_schema_compatibility(self) -> None:
        # Verify loader handles archived GLM capture layout (`logprobs.steps`)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fp8_k3.json"
            p.write_text(json.dumps({
                "schema": "hybridafd.glm53_quant_compare.v1",
                "variant": "fp8",
                "label": "FP8-B128",
                "run_spec": {"slug": "fp8_k3", "rtx_quant": "fp8", "local_layers": 3, "allow_mixed": False},
                "c1": {"pooled_tok_s": 59.18, "by_category_tok_s": {"code": 74.6}, "afd_stats": {"drafter_accept_rate": 0.6941, "swap_used_mb": 0.0}},
                "concurrency": {"C8": {"aggregate_tok_s": 90.27}},
                "prefill": {"32K_cold": {"tok_s": 576.19}},
                "logprobs": {
                    "mode": "completions_prompt_logprobs",
                    "steps": {
                        "lp_nax_350_teacher_forced": [
                            {"token": "42", "logprob": -1.2, "top_logprobs": {"42": -1.2, "9": -2.5}}
                            for _ in range(150)
                        ]
                    },
                },
            }))
            cap = qqe.load_capture(p)
            self.assertEqual(cap["slug"], "fp8_k3")
            self.assertEqual(cap["speed"]["c1_tok_s"], 59.18)
            self.assertEqual(cap["speed"]["c8_agg_tok_s"], 90.27)
            self.assertEqual(cap["speed"]["prefill_32k_tok_s"], 576.19)
            self.assertEqual(cap["prompt_meta"]["lp_nax_350_teacher_forced"]["regime"], "long_prompt_gt128")

    def test_live_capture_against_mock_openai_server(self) -> None:
        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                n_toks = max(4, min(16, len(str(body.get("prompt", "")).split())))
                plp = [
                    {
                        "101": {"logprob": -0.7, "rank": 1},
                        "202": {"logprob": -1.4, "rank": 2},
                        "303": {"logprob": -2.3, "rank": 3},
                    }
                    for _ in range(n_toks)
                ]
                resp = json.dumps({"choices": [{"text": "", "prompt_logprobs": plp}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv = HTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            cap = qqe.capture_from_server(
                url,
                slug="mock_fp8",
                model="mock-model",
                quant_cuda="fp8",
                quant_mac="nvfp4",
                local_layers=12,
                include_long_ctx=False,
            )
            self.assertEqual(cap["schema"], qqe.CAPTURE_SCHEMA)
            self.assertEqual(cap["prompts_ok"], len(qqe.TIER1_CORPUS))
            self.assertEqual(cap["errors"], {})
            self.assertTrue(cap["run_spec"]["allow_mixed"])
            self.assertGreater(cap["tokens_scored"], 0)
            with tempfile.TemporaryDirectory() as td:
                from cli.eval_progress import parse_event
                from cli.schemas import validate_eval_progress_event
                import contextlib
                import io

                root = Path(td)
                base, cand = root / "base.json", root / "cand.json"
                hw, report = root / "system.json", root / "report.json"
                target = root / "live.jsonl"
                base.write_text(json.dumps(cap))
                hw.write_text(json.dumps(dict(gpu="sim", mac="sim", mac_ram_gib=96)))
                common = ["--base", str(base), "--hardware-json", str(hw), "--bootstrap", "100"]
                args = ["--capture", "second", "--url", url, "--model", "mock-model", "--quant-cuda", "fp8",
                        "--quant-mac", "nvfp4", "--local-layers", "12", "--out", str(cand),
                        "--progress-jsonl", str(target), *common]
                self.assertEqual(qqe.main(args), 0)
                events = [parse_event(x) for x in target.read_bytes().splitlines(keepends=True)]
                for event in events:
                    self.assertEqual(validate_eval_progress_event(event), [])
                for change in ({"seq": True}, {"schema": "invalid"}, {"event": "unknown_extension"}):
                    self.assertTrue(validate_eval_progress_event({**events[0], **change}))
                self.assertEqual(events[0]["hardware"]["mac_ram_gib"], 96)
                self.assertEqual(events[-1]["status"], "ok")
                snapshots = [r for r in events if r["event"] == "s1_progress"]
                self.assertEqual(len(snapshots), len(qqe.TIER1_CORPUS))
                self.assertIsNone(snapshots[0]["kl_lb_ci95"])
                self.assertEqual(snapshots[-1]["positions_done"], snapshots[-1]["positions_total"])
                self.assertEqual(snapshots[-1]["alignment"]["dropped"], 0)
                self.assertNotIn("prompt_logprobs", target.read_text())
                with contextlib.redirect_stdout(io.StringIO()) as pipe:
                    self.assertEqual(qqe.main(["--compare", str(cand), "--out", str(report), "--progress-jsonl",
                                               "-", "--progress-root", str(root), "--json", *common]), 0)
                replay = [parse_event(x) for x in pipe.getvalue().encode().splitlines(keepends=True)]
                self.assertEqual(replay[-1]["status"], "ok")
                self.assertEqual(replay[-1]["report_paths"], ["report.json"])
                self.assertEqual(sum(row["event"] == "s1_config_done" for row in replay), 2)
                other = json.loads(cand.read_bytes())
                other["corpus_sha256"] = "e"*64
                cand.write_text(json.dumps(other))
                with self.assertRaises(ValueError):
                    qqe.compare_captures(base, [cand])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
