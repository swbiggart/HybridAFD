# SPDX-License-Identifier: Apache-2.0
"""In-memory controls and temporary isolated receipts. No live or published inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cli.catalog import Catalog
from cli.main import build_parser
from cli.plan_cmd import run_plan_cmd
from cli.plan_evidence import _expected, _mask_value, draft_speedup, identity_matches, receipt_origin, same_model
from cli.receipt_evidence import pack
from cli.schemas import BENCHMARK_SCHEMA, QUANT_QUALITY_REPORT_SCHEMA


def _stream(i, prompt=64):
    return dict(request_sha256=f"{i:064x}", prompt_tokens=prompt, completion_tokens=21,
                sha256="b"*64, framed_sha256="c"*64, finish_reason="length",
                verified_stream=True, stream_precision="exact")


def _runs():
    def run(enabled, c1, c8):
        data = dict(run_config=dict(commit="a"*40, parallel_slots=8, context_len=65536, thinking_mode="on",
                                    drafter_selection="primary" if enabled else "none", drafts_disabled=not enabled),
                    evidence=dict(raw_sha256=("1" if enabled else "2")*64),
                    c1=dict(pooled_tok_s=c1, prompts={k: dict(_stream(i), decode_s=20/c1)
                                                     for i, k in enumerate(("x", "y"), 1)}),
                    concurrency=[dict(concurrency=8, succeeded=8, agg_method="wall", agg_tok_s=c8,
                                      wall_s=round(168/c8, 4), total_out_tokens=168, total_decode_tokens=160,
                                      stream_evidence=[_stream(i) for i in range(8)])])
        return data
    metrics, control = run(True, 60, 120), run(False, 50, 150)
    control["concurrency"][0]["stream_evidence"].reverse()
    metrics.update(undrafted_control="reference", controls={"reference": control})
    return dict(fingerprint_schema=2, engine=dict(commit="a"*40, precision="exact"), metrics=metrics)


class DraftControls(unittest.TestCase):
    def test_reversal_and_per_run_key(self):
        doc = _runs()
        self.assertEqual(draft_speedup(doc, 1), 1.2)
        self.assertEqual(draft_speedup(doc, 8), .8)
        self.assertIsNone(draft_speedup(doc, 4))
        primary = doc["metrics"]
        opt = copy.deepcopy(primary)
        opt["undrafted_control"] = "optional-reference"
        opt["run_config"]["drafter_selection"] = "dflash2"
        opt["evidence"]["raw_sha256"] = "3"*64
        primary["opt_in_drafter"] = opt
        self.assertIsNone(draft_speedup(doc, 8, run=opt))
        control = primary["controls"]["optional-reference"] = copy.deepcopy(primary["controls"]["reference"])
        control["c1"]["pooled_tok_s"] = 40
        for prompt in control["c1"]["prompts"].values():
            prompt["decode_s"] = .5
        control["evidence"]["raw_sha256"] = "4"*64
        self.assertEqual(draft_speedup(doc, 1, run=opt), 1.5)
        self.assertEqual(draft_speedup(doc, 1), 1.2)

    def test_native_server_model_ids(self):
        entries = Catalog.load().public_models(include_lab=False)
        expected = {m["slug"]: m["upstream_repo"] for m in entries}
        # Each ID comes from the corresponding shipped StatsSpec.
        for slug, native in (
            ("nemotron-3-super-120b-nvfp4", "Nemotron-3-Super-120B-A12B-NVFP4"),
            ("inkling2-mini-nvfp4", "Inkling-2-Mini-NVFP4"),
            ("inkling2-small-nvfp4", "Inkling-2-Small-NVFP4"),
            ("minimax-m3-nvfp4", "MiniMax-M3-NVFP4"),
            ("hy4-flash-fp8", "Tencent/Hy4-flash-FP8"),
        ):
            if slug not in expected:
                continue
            doc = _runs()
            doc["topology"] = dict(model=dict(id=expected[slug]))
            for row in (doc["metrics"], doc["metrics"]["controls"]["reference"]):
                row["afd_stats"] = dict(model=native, server_model=slug)
            self.assertEqual(draft_speedup(doc, 1), 1.2, slug)
            self.assertTrue(same_model(slug, native))
            for other in ("ckpt", slug + "-gpu", "different/" + native, "Qwen/Qwen4-35B-A3B"):
                self.assertFalse(same_model(slug, other))
        self.assertFalse(same_model("Inkling-2-Small-NVFP4", "Inkling-2-Mini-NVFP4"))

    def test_missing_unsafe_or_different_work_is_unknown(self):
        for path, value, c in [
            (("run_config", "parallel_slots"), 16, 8), (("run_config", "context_len"), 32768, 1),
            (("run_config", "thinking_mode"), "off", 8), (("run_config", "drafts_disabled"), False, 8),
            (("run_config", "prompt_cache_gib"), 2, 1), (("evidence", "raw_sha256"), "1"*64, 1),
            (("c1", "pooled_tok_s"), float("nan"), 1), (("c1", "pooled_tok_s"), True, 1),
            (("c1", "prompts", "y", "request_sha256"), "d"*64, 1),
            (("concurrency", 0, "agg_method"), "decode", 8), (("concurrency", 0, "succeeded"), 7, 8),
            (("concurrency", 0, "stream_evidence", 0, "completion_tokens"), 30, 8),
            (("concurrency", 0, "stream_evidence", 0, "request_sha256"), "0"*64, 8),
            (("concurrency", 0, "stream_evidence", 0, "verified_stream"), False, 8),
            (("concurrency", 0, "agg_tok_s"), float("inf"), 8), (("concurrency", 0, "wall_s"), 2, 8),
        ]:
            with self.subTest(path=path):
                doc = _runs()
                row = doc["metrics"]["controls"]["reference"]
                for part in path[:-1]:
                    row = row[part]
                row[path[-1]] = value
                self.assertIsNone(draft_speedup(doc, c))
        doc = _runs()
        doc["metrics"]["concurrency"] *= 2
        self.assertIsNone(draft_speedup(doc, 8))
        self.assertEqual(draft_speedup(doc, 1), 1.2)
        del doc["metrics"]["controls"]
        self.assertIsNone(draft_speedup(doc, 1))


class ReceiptJoin(unittest.TestCase):
    def setUp(self):
        self.cat = Catalog.load()
        self.model = self.cat.get_model("deepseek-v41-flash")
        self.model.update(model_revision="revision", kernel_fingerprint="f"*64, measured_receipts=[])
        self.cat.release.update(engine_revision="a"*40, prompt_epoch="panel")
        self.args = build_parser().parse_args("plan --vram 96 --mac-ram 512 --model deepseek-v41-flash "
                                              "--local-layers 0 --slots 8 --context 65536 --link-class 100gbe "
                                              "--link-topology single_100gbe --gpu-sku nvidia_rtx_pro_6000_maxq "
                                              "--mac-sku apple_m5_ultra_80c".split())
        out = run_plan_cmd(self.args, catalog=self.cat)
        k = _expected(out["selected"], self.model, out["plan_decision"]["request"], self.cat.release)
        self.key = dict(k, workload="decode_c1")
        self.doc = _runs()
        self.doc.update(id="sample", schema=BENCHMARK_SCHEMA, trust="verified_native", certified=True,
                        kernel_fingerprint=k["kernel_fingerprint"],
                        plan_identity=dict(k, workload=dict(c1_tok_s="decode_c1", c8_agg_tok_s="decode_c8_aggregate",
                                                            prefill_32k_tok_s="prefill_cold_32768")))
        self.doc["engine"]["version"] = self.cat.release["version"]
        cold = dict(_stream(9, 32768), cached_tokens=0)
        self.doc["metrics"].update(
            parity=dict(status="exact", exact_vs_undrafted=True),
            context={"32k": dict(cold_prefill_tok_s=600, cold_cached_tokens=0, cold_warm_exact=True, prompt_tokens=32768,
                                 stream_evidence=dict(cold=cold, warm=dict(cold, cached_tokens=32760)))},
            memory=dict(swap_used_mb=0, nodes=[dict(kind="cuda", cap_gib=96, peak_gib=30),
                                               dict(kind="metal", cap_gib=440, peak_gib=300)]))
        self.doc["metrics"]["controls"]["reference"]["memory"] = copy.deepcopy(self.doc["metrics"]["memory"])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root/"benchmarks"/"receipts").mkdir(parents=True)

    def join(self, *docs):
        refs = self.model["measured_receipts"] = []
        for i, doc in enumerate(docs):
            refs.append(f"benchmarks/receipts/{i}.json")
            (self.root / refs[-1]).write_text(json.dumps(doc), encoding="utf-8")
        with patch("cli.plan_evidence.REPO_ROOT", self.root):
            return run_plan_cmd(self.args, catalog=self.cat)["selected"]["evidence"]

    def test_native_masks_and_measured_control_provenance(self):
        for run in (self.doc["metrics"], self.doc["metrics"]["controls"]["reference"]):
            run["afd_stats"] = dict(local_layers=0, local_layer_mask="0x0", execution_topology="split")
        self.assertEqual(self.join(self.doc)["c1_tok_s"]["draft_speedup"], 1.2)
        self.assertEqual(_mask_value({"local_layer_mask": "0-2,67"}),
                         _mask_value(dict(local_mask="0x7", local_layer_mask_lo="0x7", local_layer_mask_hi="0x8")))
        self.assertRaises(ValueError, _mask_value, dict(local_mask="0x8", local_layer_mask_lo="0x7",
                                                       local_layer_mask_hi="0x8"))
        for field in ({"local_layer_mask": "0x1"}, {"local_mask": "0x1"}, {"swap_used_mb": 1}):
            other = copy.deepcopy(self.doc)
            other["metrics"]["afd_stats"].update(field)
            self.assertEqual(self.join(other)["c1_tok_s"]["source"], "projected")
        for meta in (dict(source="projected"), dict(synthetic=True), dict(simulated=True), dict(publishable=False)):
            other = copy.deepcopy(self.doc)
            other["metrics"]["controls"]["reference"].update(meta)
            row = self.join(other)["c1_tok_s"]
            self.assertEqual(row["source"], "measured")
            self.assertIsNone(row["draft_speedup"])

    def test_sim_flags_cover_the_entire_run(self):
        for marker in (dict(afd_stats=dict(mac_simulate_256gb=True)),
                       dict(concurrency_stats=dict(c2=dict(mac_simulate_256gb=True))),
                       dict(roofline=dict(dag_bound=dict(simulated=True)))):
            doc = dict(self.doc, metrics=dict(self.doc["metrics"], **marker))
            self.assertEqual(receipt_origin(doc), "sim_unverified")

    def test_native_integer_flags_and_nested_evidence(self):
        for key in ("afd_stats", "afd_stats_c1"):
            for origin in ("root", "breakdown"):
                for marker in (dict(model="unknown"), dict(local_layer_mask="0x1"),
                               dict(worker_info=dict(swap_used_mb=4096)), dict(max_slots=16),
                               dict(simulate_32gb=True), dict(mac_simulate_256gb=1)):
                    doc = copy.deepcopy(self.doc)
                    target = doc if origin == "root" else doc["metrics"].setdefault("breakdown", {})
                    target[key] = marker
                    self.assertEqual(self.join(doc)["c1_tok_s"]["source"], "projected", (key, origin, marker))
        for flag, expected in ((0, "measured"), (1, "sim_unverified"), (2, "sim_unverified"),
                               (False, "measured"), (True, "sim_unverified"), (None, "test_only"),
                               ("0", "test_only"), (1.0, "test_only")):
            doc = dict(self.doc, metrics=dict(self.doc["metrics"], afd_stats=dict(mac_simulate_256gb=flag)))
            self.assertEqual(receipt_origin(doc), expected, flag)
        for field in ("kv_pages_total", "drafter_mode", "mac_simulate_256gb"):
            doc = copy.deepcopy(self.doc)
            m = doc["metrics"]
            for r, on in ((m, True), (m["controls"]["reference"], False)):
                r["breakdown"] = dict(afd_stats=dict(kv_pages_total=55, mac_simulate_256gb=0,
                                                     drafter_mode="dspark" if on else "none"))
            self.assertEqual(self.join(doc)["c1_tok_s"]["draft_speedup"], 1.2)
            m["controls"]["reference"]["breakdown"]["afd_stats"][field] = "dspark" if field == "drafter_mode" else 1
            self.assertIsNone(self.join(doc)["c1_tok_s"]["draft_speedup"], field)

    def test_null_prefix_is_distinct_from_an_explicit_empty_mask(self):
        self.assertIsNone(_mask_value(dict(local_layer_mask=None)))
        self.assertEqual(_mask_value(dict(local_layer_mask="0x0")), 0)
        for text in (",", " ", "0,,1", "1,"):
            self.assertRaises(ValueError, _mask_value, dict(local_layer_mask=text))
        self.doc["topology"] = dict(placement=dict(local_layer_mask=None))
        self.assertEqual(self.join(self.doc)["c1_tok_s"]["source"], "measured")

    def test_each_identity_component_is_required_and_typed(self):
        self.assertTrue(identity_matches(self.key, self.key))
        for key in self.key:
            with self.subTest(key=key):
                changed = self.key.copy()
                del changed[key]
                self.assertFalse(identity_matches(self.key, changed))
                changed[key] = True if self.key[key] == 1 else "mismatch"
                self.assertFalse(identity_matches(self.key, changed))

    def test_each_axis_proves_its_own_work_and_provenance(self):
        axes = self.join(self.doc)
        self.assertEqual(axes, self.join(pack(self.doc)))
        self.assertEqual(axes["c1_tok_s"]["draft_speedup"], 1.2)
        self.assertEqual(axes["c8_agg_tok_s"]["draft_speedup"], .8)
        self.assertEqual(axes["prefill_32k_tok_s"]["value"], 600)
        self.assertEqual(axes["c4_agg_tok_s"]["source"], "projected")
        self.assertIsNone(axes["c4_agg_tok_s"]["draft_speedup"])
        self.assertIsNone(axes["c16_agg_tok_s"]["value"])
        self.doc["metrics"]["context"]["32k"]["prompt_tokens"] = 8192
        del self.doc["metrics"]["controls"]
        axes = self.join(self.doc)
        self.assertEqual(axes["prefill_32k_tok_s"]["source"], "projected")
        self.assertEqual(axes["c1_tok_s"]["source"], "measured")
        self.assertIsNone(axes["c8_agg_tok_s"]["draft_speedup"])

    def test_report_rates_must_resolve_to_the_same_public_axis(self):
        self.join(pack(self.doc))
        k = self.key
        row = dict(slug="reference", quant_cuda=k["quant_cuda"], quant_mac=k["quant_mac"],
                   local_layers=k["local_layers"], local_mask=k["local_layer_mask"], overall=dict(mean_kl_coarsened_lb=0),
                   speed=dict(c1_tok_s=60), speed_evidence=dict(source="measured", receipt_id="sample", identity=k))
        report = dict(schema=QUANT_QUALITY_REPORT_SCHEMA, model=k["model"], model_revision=k["model_revision"],
                      corpus_sha256="c"*64, candidates=[row], base_slug="reference",
                      holm_family=dict(id="screen", scope="paired", m=0),
                      kl_method="coarsened_dpi_lower_bound_primary_with_imputed_diagnostic",
                      hardware=dict(gpu=k["gpu_sku"], mac=k["mac_sku"], link=k["link_class"], vram_gib=96,
                                    mac_ram_gib=512, gpu_count=1, mac_count=1, precision="exact"))
        path = self.root/"local.json"
        args = build_parser().parse_args(["plan", "--fidelity-report", str(path)])

        def points():
            path.write_text(json.dumps(report))
            with patch("cli.plan_evidence.REPO_ROOT", self.root):
                return run_plan_cmd(args, catalog=self.cat)["fidelity_pareto"]["points"]

        hit, = points()
        self.assertEqual(hit["source"], "measured")
        self.assertEqual(hit["metric_path"], "metrics.c1.pooled_tok_s")
        report["hardware"]["mac_count"] = 2
        self.assertFalse(points())
        report["hardware"]["mac_count"] = 1
        row["speed"]["c1_tok_s"] += 1
        self.assertFalse(points())

    def test_caps_conflicts_and_near_matches(self):
        for doc in (dict(self.doc, synthetic=True), dict(self.doc, trust=None), dict(self.doc, certified=False),
                    dict(self.doc, plan_identity=dict(self.key, model_revision="other")),
                    dict(self.doc, kernel_fingerprint="e"*64)):
            self.assertEqual(self.join(doc)["c1_tok_s"]["source"], "projected")
        extra = dict(self.doc, id="other")
        self.assertEqual(self.join(self.doc, extra)["c1_tok_s"]["reason"], "conflicting_receipts")
        self.model["canonical_receipt_id"] = "other"
        self.assertEqual(self.join(self.doc, extra)["c1_tok_s"]["receipt_id"], "other")
        self.doc["topology"] = dict(nodes=[dict(kind="metal", simulated=dict(host_device="physical", cap_gib=440))])
        self.assertEqual(self.join(self.doc)["c1_tok_s"]["source"], "projected")
        self.doc["trust"] = "sim_cap"
        self.assertEqual(self.join(self.doc)["c1_tok_s"]["source"], "sim")
        self.doc["metrics"]["memory"]["swap_used_mb"] = 1
        self.assertEqual(self.join(self.doc)["c1_tok_s"]["source"], "projected")

    def test_timings_and_reply_evidence_are_required_for_each_measured_rate(self):
        doc = self.doc
        prompts = doc["metrics"]["c1"]["prompts"]
        prompts["x"]["undrafted_sha256"] = "e" * 64
        self.assertEqual(self.join(doc)["c1_tok_s"]["source"], "projected")
        del prompts["x"]["undrafted_sha256"]
        for value in prompts.values():
            del value["decode_s"]
        del doc["metrics"]["concurrency"][0]["wall_s"]
        axes = self.join(doc)
        self.assertEqual(axes["c1_tok_s"]["source"], "projected")
        self.assertEqual(axes["c8_agg_tok_s"]["source"], "projected")

    def test_contradictory_evidence_cannot_be_certified_by_an_identity(self):
        for path, value in [(("config",), dict(local_layers=1)), (("metrics", "parity", "matched"), "1/2"),
                            (("topology",), dict(placement=dict(local_layers=22))),
                            (("topology",), dict(model=dict(id="not-the-measured-model"))),
                            (("metrics", "afd_stats"), dict(local_layers=99)),
                            (("metrics", "afd_stats"), dict(server_model="foreign")),
                            (("metrics", "concurrency_stats"), {"c8": {"context_len": 123}}),
                            (("source",), "projected"), (("source",), "sim"),
                            (("sim",), True), (("id",), "sim-96"), (("tags",), ["SIM"]),
                            (("rig",), {"nodes": [{"simulated": {"cap_gib": 96}}]}),
                            (("metrics", "evidence"), {}), (("metrics", "synthetic"), True),
                            (("metrics", "memory", "nodes", 1, "cap_gib"), 512),
                            (("metrics", "memory", "nodes", 1, "swap_delta_mb"), 1),
                            (("metrics", "run_config", "drafter_selection"), "none")]:
            doc = copy.deepcopy(self.doc)
            row = doc
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path):
                self.assertFalse(any(axis["source"] in ("measured", "sim") for axis in self.join(doc).values()))
