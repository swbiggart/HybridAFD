#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Pages checks: measured-only static site gate plus planner/calibration parity."""
from __future__ import annotations

from copy import deepcopy
import gzip
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import build_pages_site as pages  # noqa: E402
from cli.afd_adapter import schema_bridge  # noqa: E402
from cli.main import build_parser  # noqa: E402
from cli.plan_cmd import run_plan_cmd  # noqa: E402
from tests.test_pareto_ranking import _synthetic_byo_registry  # noqa: E402
from tests.test_workflows import parse_workflow_yaml  # noqa: E402

RELEASE = (ROOT / "VERSION").read_text().strip().removeprefix("v")
MANIFEST = "tests/fixtures/calibration_manifest.json"
SAMPLE = {
    "rtx_5080_16g|mac_48g_m4pro|1|1gbe",
    "rtx_5080_16g|mac_128g_m5max|1|2.5gbe",
    "rtx_5090_32g|mac_48g_m4pro|1|2.5gbe",
    "rtx_5090_32g|mac_96g_m5ultra|1|10gbe",
    "rtx_5090_32g|mac_512g_m5ultra|1|10gbe",
    "2x_rtx_5090_64g|mac_128g_m5max|1|10gbe",
    "rtx_pro_6000_96g|mac_256g_m5ultra|1|10gbe",
    "rtx_pro_6000_96g|mac_96g_m5ultra|1|tb5_pcie_100gbe",
    "2x_rtx_pro_6000_192g|mac_512g_m5ultra|2|tb5_pcie_100gbe",
    "2x_rtx_pro_6000_192g|mac_256g_m5ultra|2|dual_10gbe_striped",
    "1x_dgx_spark_128g|mac_48g_m4pro|1|2.5gbe",
    "2x_dgx_spark_256g|mac_128g_m5max|1|2.5gbe",
}
ALL_GOALS = "rtx_5090_32g|mac_96g_m5ultra|1|10gbe"
REQUESTS = [r for r in pages._requests() if r[0] == "standalone" or r[1] == ALL_GOALS
            or (r[2] == "balanced" and r[1] in SAMPLE)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def build(out, *, source=ROOT, release=RELEASE):
    return pages.build_pages_site(source_dir=source, out_dir=out, release=release, check=True)


def stage(root):
    """Independent public input tree, including compact snapshot references and native pins."""
    cat, models = pages._filter_catalog_for_release(ROOT, RELEASE)
    dump(root / "models/catalog.json", cat)
    names = {
        "VERSION",
        *("site/" + n for n in pages.SHELL_FILES),
        *("dashboard/ui/components/" + n for n in pages.FABRIC_COMPONENT_FILES),
    }
    if (ROOT / "benchmarks/native_pins.json").is_file():
        names.add("benchmarks/native_pins.json")
    paths = {rel for m in models for rel in m["measured_receipts"]}
    for name in names | paths:
        dst = root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
    manifest = read(ROOT / MANIFEST)
    manifest["entries"] = [e for e in manifest["entries"] if e["receipt_path"] in paths]
    manifest["receipt_count"] = len(manifest["entries"])
    for entry in manifest["entries"]:
        for snap in entry["frozen_snapshots"].values():
            for field in ("cluster", "fabric"):
                if field in snap:
                    tab = manifest.setdefault(field + "s", {})
                    key = field + str(len(tab))
                    tab[key] = snap.pop(field)
                    snap[field + "_ref"] = key
    dump(root / MANIFEST, manifest)
    return manifest


def roundtrip(value):
    tables = pages.PlanTables()
    ref = tables.add(value)
    wire = json.loads(pages._json(tables.packed()))
    return pages.decode_plan(pages.hydrate_plan_tables(wire), ref)


class PagesReceiptsSiteTests(unittest.TestCase):
    """Fast measured-only static site gate."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name) / "pages"
        cls.meta = build(cls.out)
        cls.receipts = read(cls.out / "data/receipts.json")
        data, _ = pages._filter_catalog_for_release(ROOT, RELEASE)
        cls.catalog = pages.Catalog(data, path=ROOT / "models/catalog.json")

    def test_release_gate_and_no_future_or_private_slug(self):
        self.assertEqual(pages.DATA_ROOTS, ("receipts",))
        self.assertLess(pages.parse_version("0.3.0-rc1"), pages.parse_version("0.3.0"))
        self.assertEqual(pages.parse_version("v0.3.0"), pages.parse_version("0.3.0"))
        active = set(self.meta["active_models"])
        raw = read(ROOT / "models/catalog.json")
        for m in raw["models"]:
            if m.get("lab_only") or not m.get("public_release"):
                self.assertNotIn(m["slug"], active)
        self.assertEqual(self.receipts["source_sha256"], self.meta["source_sha256"])
        self.assertNotIn("git_sha", self.receipts)
        self.assertFalse((self.out / "data/predictions.json").exists())
        self.assertFalse((self.out / "data/calibration.json").exists())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            for version in ("0.3.0-rc1", "v999.0.0", "latest"):
                with self.assertRaises(ValueError):
                    build(out, release=version)
                self.assertFalse(out.exists())
            early = build(out, release="0.1.0")
            self.assertEqual(early["active_models"], ["deepseek-v41-flash"])
            self.assertNotIn("qwen4-35b", (out / "data/receipts.json").read_text())

    def test_provenance_pins_masks_fidelity_and_facets(self):
        self.assertEqual(pages._trust({"rig": {}}), "unverified")
        self.assertEqual(pages._trust({"trust": "verified_native"}), "verified_native")
        self.assertEqual(pages._trust({"trust": "sim_cap", "simulated": True}), "verified_sim")
        self.assertEqual(pages._trust({"trust": "sim_cap"}), "unverified")
        self.assertEqual(pages._trust({"trust": "verified_native", "rig": {"nodes": [{"simulated": True}]}}),
                         "unverified")
        self.assertEqual(pages._trust({"trust": "verified_native", "synthetic": True}), "unverified")
        self.assertEqual(pages._trust({"rig": {"simulated": False}}), "verified_native")
        self.assertEqual(pages._trust({"rig": {"simulated": False, "nodes": [{"simulated": True}]}}),
                         "verified_sim")

        # Pin eligibility fails closed on test_only, synthetic, simulated, or explicit trust records.
        self.assertFalse(pages._eligible_for_native_pin({"test_only": True}))
        self.assertFalse(pages._eligible_for_native_pin({"synthetic": True}))
        self.assertFalse(pages._eligible_for_native_pin({"trust": "sim_cap"}))
        self.assertFalse(pages._eligible_for_native_pin({"rig": {"simulated": True}}))
        self.assertTrue(pages._eligible_for_native_pin({"rig": {"label": "Native uncapped"}}))

        recs = self.receipts["hybrid_receipts"]
        baselines = self.receipts["standalone_baselines"]
        all_runs = [*recs, *baselines]
        self.assertTrue(baselines)
        self.assertTrue(all(r.get("card_svg") for r in all_runs))
        # Standalone cards must not mislabel drafted runs as Undrafted decode and must show peak GiB.
        for b in baselines:
            svg_txt = (self.out / b["card_svg"]).read_text(encoding="utf-8")
            if b["id"] == "standalone_m5ultra_512g_nemotron3_super_nvfp4":
                self.assertIn("Undrafted decode", svg_txt)
            else:
                self.assertNotIn("Undrafted decode", svg_txt)
            if b["id"] == "standalone_m5ultra_512g_minimax_m3_nvfp4":
                self.assertIn("252.6 / 440 GiB", svg_txt)
                self.assertIn("Copy-drafter decode", svg_txt)
        self.assertTrue(any(r["hardware"]["local_layers"] == 0 for r in recs))
        self.assertTrue(any(r["hardware"]["rank1_local_layers"] is not None for r in recs))

        # Native pins upgrade the 4 uncapped hybrid runs cleanly; 0 hybrid runs remain unverified.
        self.assertEqual(sum(r["trust_tier"] == "verified_native" for r in recs), 4)
        self.assertEqual(sum(r["trust_tier"] == "unverified" for r in recs), 0)

        # Mixed-quant sandwiches carry accurate weights_label rather than pure BF16.
        by_id = {r["id"]: r for r in all_runs}
        self.assertEqual(by_id["qwen4-35b-bf16-fp8-knapsack-k8-sim5090-sim96g-m5ultra-100gbe"]["weights_label"], "BF16+FP8 K=8")
        self.assertEqual(by_id["standalone-rtx6000-96g-qwen4-bf16-fp8-k8"]["weights_label"], "BF16+FP8 K=8")

        # Fidelity KL + Stage 2 extracted on the 4 measured Qwen4 runs.
        with_fidelity = [r for r in all_runs if r.get("fidelity")]
        self.assertEqual(len(with_fidelity), 4)
        for r in with_fidelity:
            self.assertIn("kl", r["fidelity"])
            self.assertIn("stage2", r["fidelity"])
            self.assertTrue(r["fidelity"]["stage2"]["benchmarks"])

        # Facet counts sum exactly to total runs.
        facets = self.receipts["facets"]
        self.assertEqual(sum(f["count"] for f in facets["gpu"]), len(all_runs))
        self.assertEqual(sum(f["count"] for f in facets["mac"]), len(all_runs))

        # Mask layers live directly on receipts.json models for full fabric coverage.
        masks = {m["slug"]: m["mask_layers"] for m in self.receipts["models"]}
        self.assertTrue(any(masks.values()))
        for rec in recs:
            hw = rec["hardware"]
            raw = pages.receipt_evidence.loads((ROOT / rec["receipt_path"]).read_text())
            for key in ("wire_req_bytes", "wire_resp_bytes"):
                self.assertEqual(hw[key], raw["topology"]["model"].get(key))
            if rec["trust_tier"] == "verified_sim":
                self.assertTrue(rec["sim"])
                self.assertEqual(hw["local_layers"], raw["config"]["local_layers"])
            mask = hw["local_layer_mask"]
            if mask is not None:
                indices = pages.parse_layer_mask_spec(mask, pages.model_backbone_layers(self.catalog.get_model(rec["model_slug"])))
                self.assertEqual(masks[rec["model_slug"]][mask], sorted(indices))
            for node in hw["nodes"]:
                found = next((n for n in raw["metrics"]["memory"]["nodes"] if n["node_id"] == node["id"]), None)
                if found:
                    self.assertEqual(node["used_gib"], found["peak_gib"])
                    self.assertEqual(node["mem_limit_gib"], found["limit_gib"])
            metric = rec["metrics"]
            windows = {r["prompt_tokens"]: r["cold_tok_s"] for r in metric["prefill"]}
            for n in (8, 32):
                self.assertEqual(metric[f"prefill_{n}k_tok_s"], windows.get(n * 1024))
            if raw.get("fingerprint_schema") != 2:
                self.assertFalse(any(metric["draft_effect"]["primary"].values()))
            self.assertNotIn("text_preview", (self.out / rec["receipt_json"]).read_text())

        # Native pin fails closed back to unverified if receipt bytes or hash change.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "stage"
            stage(root)
            pins_path = root / "benchmarks/native_pins.json"
            pins_doc = read(pins_path)
            pins_doc["pins"][0]["sha256"] = "0" * 64
            dump(pins_path, pins_doc)
            out = Path(tmp) / "site"
            build(out, source=root)
            built = read(out / "data/receipts.json")
            target_rel = pins_doc["pins"][0]["receipt_path"]
            target_rec = next(r for r in built["hybrid_receipts"] if r["receipt_path"] == target_rel)
            self.assertEqual(target_rec["trust_tier"], "unverified")

        memory = pages._extract_memory_summary({"memory": {"swap_delta_mb": 0, "system_swap_used_mb": 17}})
        self.assertEqual((memory["swap_delta_mb"], memory["swap_used_mb"]), (0, 17))
        self.assertIsNone(pages._extract_memory_summary({})["swap_used_mb"])
        for length in (128, 256, 512, None):
            row = {"agg_method": "wall", "max_completion_tokens": length}
            self.assertEqual(pages._detect_prompt_set_epoch({"metrics": {"concurrency": [row]}}),
                             f"{length}-tok" if length else "unknown")

    def test_staged_builds_are_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            source = base / "stage"
            stage(source)
            for name in ("one", "two"):
                build(base / name, source=source)
            self.assertEqual(read(base / "one/data/receipts.json")["standalone_baselines"], [])
            self.assertFalse(any((base / "one/assets/cards").glob("*")))
            for f in (base / "one").rglob("*"):
                if f.is_file():
                    self.assertEqual(f.read_bytes(), (base / "two" / f.relative_to(base / "one")).read_bytes())

    def test_relative_assets_renderer_palette_and_packaging(self):
        css = (self.out / "tokens.css").read_text()
        self.assertEqual(css, pages.generate_tokens_css())
        for key in ("PLANE", "PANEL", "SCREEN", "INK1", "CYAN", "GREEN", "VIOLET", "MAG_3", "WARN", "FAULT"):
            name = key.lower().replace("_", "-").replace("ink1", "ink-1")
            self.assertIn(f"--{name}: {pages.TOKENS[key].css};", css)
        for name in pages.FABRIC_COMPONENT_FILES:
            self.assertEqual((self.out / "components" / name).read_bytes(),
                             (ROOT / "dashboard/ui/components" / name).read_bytes())
        arch = next(m["arch"] for m in self.receipts["models"] if m["slug"] == "deepseek-v41-flash")
        self.assertEqual((arch["layers"], arch["experts"], arch["features"]["engram_layers"]), (40, 384, [1, 14]))
        self.assertEqual(arch["drafter"]["name"], "DSpark")
        models = {m["slug"]: m["arch"] for m in self.receipts["models"]}
        self.assertEqual(models["hy4-flash-fp8"]["features"]["engram_layers"], [1, 11, 21, 31])
        for model in models.values():
            for total, pair in model["wire_by_total"].items():
                self.assertEqual(sum(pair), int(total))
        package = ROOT / "packages/fabrictune"
        self.assertIn("data/host_calibration.json", (package / "pyproject.toml").read_text())
        self.assertTrue((package / "src/fabrictune/data/host_calibration.json").is_file())

    def test_budget_and_measured_only_data_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = shutil.copytree(self.out, Path(tmp) / "site")
            before = pages.verify_built_site(out)
            self.assertTrue(before["ok"], before["errors"])
            self.assertEqual(pages.MAX_DATA_GZIP_BYTES, 512000)
            self.assertLess(before["total_gzip_bytes"], pages.MAX_DATA_GZIP_BYTES)
            rel = "nested/shard.json"
            extra = out / "data" / rel
            dump(extra, {"more": "a" * 20})
            after = pages.verify_built_site(out, max_gzip_bytes=before["total_gzip_bytes"])
            self.assertFalse(after["ok"])
            self.assertEqual(after["files"][rel]["gzip_bytes"], len(gzip.compress(extra.read_bytes(), mtime=0)))
            extra.unlink()
            for change in (
                {"release": "7.8.9"},
                {"priors_version": "?"},
                {"synthetic": True},
                {"predicted_benchmark": {}},
                {"band_pct": 10.0},
            ):
                dump(out / "data/receipts.json", {**self.receipts, **change})
                self.assertFalse(pages.verify_built_site(out)["ok"], str(change))

    def test_untrusted_input_output_and_stage_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "stage"
            out = Path(tmp) / "out"
            stage(root)
            for rel in ("site/index.html", "dashboard/ui/components/core.js",
                        self.receipts["hybrid_receipts"][0]["receipt_path"]):
                src = root / rel
                src.unlink()
                with self.assertRaises(FileNotFoundError):
                    build(out, source=root)
                src.symlink_to(ROOT / rel)
                with self.assertRaises(ValueError):
                    build(out, source=root)
                src.unlink()
                shutil.copyfile(ROOT / rel, src)
            with self.assertRaisesRegex(ValueError, "verification"):
                pages.build_pages_site(source_dir=root, out_dir=out, check=False)
            with self.assertRaises(ValueError):
                pages.build_pages_site(source_dir=root, site_src_dir=ROOT / "site", out_dir=out)
            self.assertFalse(out.exists())
            out.mkdir()
            stale = out / "old"
            stale.write_text("preserve")
            with self.assertRaises(ValueError):
                build(out, source=root)
            self.assertEqual(stale.read_text(), "preserve")
            with self.assertRaises(ValueError):
                pages._file(root, "../VERSION")
            with self.assertRaises(ValueError):
                pages._file(root, "/VERSION")
            probe = root / "probe.json"
            for invalid in ('{"a":1,"a":2}', '{"value":NaN}', '{"lab_only":true}',
                            '{"publishable":false}', '{"nested":[{"synthetic":true}]}', '{"__proto__":{}}',
                            '{"synthetic":"true"}', '{"publishable":0}'):
                probe.write_text(invalid)
                with self.assertRaises(ValueError):
                    pages._read_doc(probe)

    def test_shared_card_needs_explicit_release_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = self.receipts["hybrid_receipts"][0]
            rel = item["receipt_path"]
            raw = pages._read_doc(ROOT / rel)
            slug = re.sub(r"[^a-z0-9]+", "-", raw["topology"]["model"]["name"].lower()).strip("-") + "-shared"
            card = f"assets/cards/{slug}/card.svg"
            src = root / "docs" / card
            src.parent.mkdir(parents=True)
            src.write_text('<svg><rect fill="url(#a)"/></svg>')
            matrix = root / "docs/HARDWARE_MATRIX.md"
            row = f"| [SVG]({card}) · [JSON](../{rel}) |"
            out = root / "out"
            matrix.write_text(row.replace(rel, "other.json"))
            self.assertIsNone(pages._resolve_card_svg(root, out, raw, rel))
            matrix.write_text(row)
            self.assertEqual(pages._resolve_card_svg(root, out, raw, rel), card)
            self.assertEqual((out / card).read_bytes(), src.read_bytes())
            matrix.write_text(row + "\n" + row.replace(slug, "other"))
            with self.assertRaises(ValueError):
                pages._resolve_card_svg(root, out, raw, rel)

    def test_bad_identity_and_active_svg_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage(root)
            item = self.receipts["hybrid_receipts"][0]
            path = root / item["receipt_path"]
            raw = pages._read_doc(path)
            raw["topology"]["model"]["id"] = "wrong"
            dump(path, raw)
            out = root / "attempt"
            with self.assertRaisesRegex(ValueError, "identity"):
                build(out, source=root)
            self.assertFalse(out.exists())
            card = root / "docs/assets/cards" / pages._model_rig_slug(raw) / "card.svg"
            card.parent.mkdir(parents=True)
            for unsafe in ("<script/>", '<g onload="alert(1)"/>', '<use href="//example.invalid"/>',
                           '<style>@import "hidden";</style>', '<rect fill="url(elsewhere)"/>',
                           '<style>&#64;import "hidden";</style>', '<rect fill="&#117;rl(elsewhere)"/>'):
                card.write_text(f"<svg>{unsafe}</svg>")
                with self.assertRaises(ValueError):
                    pages._resolve_card_svg(root, out, raw)
            self.assertFalse(out.exists())

    def test_private_paths_and_broken_static_links_fail_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = shutil.copytree(self.out, Path(tmp) / "site")
            script = out / "app.js"
            original = script.read_text()
            for bad in ("/" + "home/operator/private", "192." + "168.1.1", "node." + "lan",
                        'fetch("https://example.invalid/")', 'import "./absent.js"', 'import "/external.js"',
                        'import("//example.invalid/")', 'new WebSocket("wss://example.invalid")',
                        "node." + "local", "/srv/" + "llm/data", "hf_" + "A" * 20,
                        "withheld-model", "Gate" + " 5", "Road" + "map",
                        "Tes" + "sera", "sku" + " only", "Proj" + "ected", "Cali" + "bration"):
                script.write_text(original + "\n" + bad)
                result = pages.verify_built_site(out, forbidden_slugs=["withheld-model"])
                self.assertFalse(result["ok"], bad)
            script.write_text(original)
            style = out / "styles.css"
            css = style.read_text()
            style.write_text(css + '\n@import "//example.invalid";')
            self.assertFalse(pages.verify_built_site(out)["ok"])
            style.write_text(css)
            card = self.receipts["hybrid_receipts"][0]
            (out / card["receipt_json"]).unlink()
            self.assertFalse(pages.verify_built_site(out)["ok"])

    def test_shell_relative_fetches_and_measured_only_ui(self):
        tags = []

        class Shell(HTMLParser):
            def handle_starttag(self, tag, attrs):
                tags.append((tag, dict(attrs)))

        html = (self.out / "index.html").read_text()
        Shell().feed(html)
        ids = [a["id"] for _, a in tags if "id" in a]
        self.assertEqual(len(ids), len(set(ids)))
        for _, attrs in tags:
            for ref in ("aria-controls", "aria-labelledby", "for"):
                if ref in attrs:
                    self.assertIn(attrs[ref], ids)
        self.assertEqual(sum(a.get("role") == "tab" for _, a in tags), 0)
        app = (self.out / "app.js").read_text()
        self.assertTrue(set(re.findall(r'\$\("([^"]+)"\)', app)) <= set(ids))
        self.assertEqual(set(re.findall(r'fetch\("([^"]+)"\)', app)),
                         {"./data/" + k + ".json" for k in pages.DATA_ROOTS})
        self.assertNotIn(".sort(", app)
        self.assertNotIn(".performance", app)
        self.assertNotIn("eval(", app)
        self.assertNotIn("/api/", app)
        self.assertNotIn("/api/", (self.out / "fabric-view.js").read_text())
        self.assertNotIn("buildTopologyForPlan", (self.out / "fabric-view.js").read_text())

    def test_upload_and_deploy_are_public_main_only(self):
        workflow = parse_workflow_yaml((ROOT / ".github/workflows/pages.yml").read_text())
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        self.assertEqual(set(workflow["on"]), {"push", "pull_request", "workflow_dispatch"})
        self.assertEqual(workflow["on"]["push"]["branches"], ["main"])
        for event in ("push", "pull_request"):
            paths = workflow["on"][event]["paths"]
            for source in ("cli/**", "packages/eval_contracts/**", "packages/fabrictune/**", "bench/**",
                           "docs/HARDWARE_MATRIX.md", "slicer/slice.py", "tools/tune_runner.py", "packages/__init__.py",
                           "models/catalog.json", "benchmarks/receipts/**", "benchmarks/baselines/**",
                           "benchmarks/native_pins.json"):
                self.assertIn(source, paths)
        build_job, deploy = (workflow["jobs"][k] for k in ("build", "deploy"))
        public = "github.repository == 'swbiggart/HybridAFD' && github.event.repository.visibility == 'public'"
        trusted = (public + " && github.ref == 'refs/heads/main' && "
                   "(github.event_name == 'push' || github.event_name == 'workflow_dispatch')")
        self.assertEqual(build_job["if"], public)
        self.assertNotIn("permissions", build_job)
        upload, = [step for step in build_job["steps"] if "upload-pages-artifact@" in step.get("uses", "")]
        self.assertEqual(upload["if"], trusted)
        self.assertEqual(upload["with"]["path"], "_site")
        self.assertEqual(deploy["if"], trusted)
        self.assertEqual(deploy["needs"], ["build"])
        self.assertEqual(deploy["permissions"], {"pages": "write", "id-token": "write"})
        for job in (build_job, deploy):
            for step in job["steps"]:
                if "uses" in step:
                    self.assertRegex(step["uses"], r"@[0-9a-f]{40}$")
                self.assertNotIn("--no-check", step.get("run", ""))


class PlannerAndCalibrationParityTests(unittest.TestCase):
    """Offline planner grid and calibration parity tests (kept active while Pages is measured-only)."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name) / "work"
        cls.out.mkdir()
        filtered_cat_dict, active_models = pages._filter_catalog_for_release(ROOT, RELEASE)
        cls.catalog = pages.Catalog(filtered_cat_dict, path=ROOT / "models/catalog.json")
        cls.parser = build_parser()
        cls.receipts, cls.allowed = pages._build_receipts_payload(
            ROOT, cls.out, active_models, release=RELEASE, filtered_cat=cls.catalog,
        )
        cls.cal, pairs = pages._build_calibration_payload(
            ROOT, cls.catalog, cls.allowed, cls.receipts, release=RELEASE,
        )
        with patch.object(pages, "_requests", return_value=REQUESTS):
            cls.pred = pages._build_predictions_payload(
                cls.catalog, cls.receipts, pairs, release=RELEASE,
            )
        cls.tables = pages.hydrate_plan_tables(cls.pred["tables"])

    def test_every_profile_goal_and_route_is_requested_once(self):
        rows = list(pages._requests())
        self.assertEqual(len({tuple(row[:3]) for row in rows}), len(rows))
        self.assertEqual(set(self.pred["hybrid"]), SAMPLE)
        self.assertEqual(set(self.pred["hybrid"][ALL_GOALS]), set(pages.plan_cmd.PHYSICS_GOALS))
        self.assertEqual(len(self.pred["standalone"]), 9)
        self.assertEqual(len(rows), 427 * len(pages.plan_cmd.PHYSICS_GOALS) + 9)
        self.assertEqual({link["link_topology"] for link in self.pred["link_profiles"] if link["striped"]},
                         set(pages.plan_cmd.DUAL_LINK_TOPOLOGIES))
        for section, key, _, flags in rows:
            if section == "hybrid":
                _, _, count, link = key.split("|")
                self.assertEqual(flags[flags.index("--mac-count") + 1], count)
                if link.startswith("dual_"):
                    self.assertEqual(count, "2")
                    self.assertEqual(flags[flags.index("--link-topology") + 1], link)

    def test_shipping_mac_profiles(self):
        self.assertEqual({row["id"] for row in pages.MAC_PROFILES}, {
            "mac_48g_m4pro", "mac_128g_m5max", "mac_96g_m5ultra",
            "mac_256g_m5ultra", "mac_512g_m5ultra",
        })

    def test_decoded_grid_matches_cli_including_errors_and_presets(self):
        self.assertEqual(pages.plan_cmd.REPO_ROOT, ROOT)
        presets = run_plan_cmd(self.parser.parse_args(["plan", "--list-presets", "--json"]), catalog=self.catalog)
        self.assertEqual(set(self.pred["presets"]), {p["name"] for p in presets["presets"]})
        cases = REQUESTS + [("presets", p["name"], "balanced", ["--preset", p["name"]]) for p in presets["presets"]]
        outcomes = set()
        for section, key, goal, flags in cases:
            with self.subTest(section=section, key=key, goal=goal):
                got = pages.decode_plan(self.tables, self.pred[section][key][goal])
                argv = ["plan", *flags, "--json"]
                try:
                    expected = run_plan_cmd(self.parser.parse_args(argv), catalog=self.catalog)
                except pages.HybridAFDError as exc:
                    expected = exc.to_dict()
                outcomes.add(expected["ok"])
                self.assertEqual(got["argv"], argv)
                self.assertEqual(pages._json(got["payload"]), pages._json(expected))
        self.assertEqual(outcomes, {False, True})

    def test_quantization_floors_and_private_iq(self):
        hw = ["--vram", "96", "--mac-ram", "256", "--model", "auto",
              "--gpu-sku", "nvidia_rtx_pro_6000_maxq", "--mac-sku", "apple_m5_ultra_80c"]

        def request(*flags):
            value = pages._plan(self.parser, self.catalog, [*hw, *flags])
            self.assertEqual(roundtrip(value), value)
            return value["payload"]

        self.assertEqual(request("--goal", "pareto")["code"], "ERR_NON_INTERACTIVE_MISSING_ARG")
        for flag in ("--min-tok-s", "--min-ctx"):
            failure = request(flag, "99999999")
            self.assertEqual(failure["code"], "ERR_NO_FEASIBLE_CANDIDATE")
            self.assertTrue(failure["details"]["near_misses"])
        strict = request("--all-quants", "--min-quality", "tier_a")
        self.assertEqual(strict["selected"]["quality_tier"], "tier_a")
        self.assertTrue(strict["quality_tiers"])
        self.assertTrue(request("--allow-compressed", "--min-quality", "tier_d")["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "local.json"
            dump(source, schema_bridge(_synthetic_byo_registry(), direction="to_hybridafd"))
            for mode in ("lower_band", "point"):
                res = request("--goal", "pareto", "--floor-mode", mode, "--intelligence-file", str(source))
                self.assertEqual(res["selected"]["model"], res["pareto"]["winner"]["model_id"])
                self.assertEqual(res["pareto"]["floor_mode"], mode)
                self.assertTrue(res["pareto"]["frontier"])
        self.assertNotIn("effective_iq", pages._json(self.pred))

    def test_extensions_round_trip_stable_order_and_unavailable_axes(self):
        decision = dict(schema=pages.schemas.PLAN_DECISION_SCHEMA, goal="balanced", execution_topology="split",
                        selected_id="b", ranked_ids=["b", "a"], rejections={"c": "quality_floor"},
                        request_id="7" * 64, basis="predicted_benchmark", code=None, near_misses=[],
                        unranked=["x"], recommendation="projected")
        fidelity = dict(schema=pages.schemas.FIDELITY_PARETO_SCHEMA, speed_metric="c8_agg_tok_s",
                        frontier=["b"], dominated=["a"], excluded={"x": "missing_metric"},
                        points=[dict(id="b", kl=0, speed=80, source="projected", receipt_id=None)],
                        conclusion="inconclusive", recommendation=None)
        extensions = dict(plan_decision=decision, fidelity_pareto=fidelity,
                          finalist_deck=dict(schema=pages.schemas.FINALIST_DECK_SCHEMA,
                                             status="pending", recommendation=None))
        rows = [dict(model=k, fits=k != "c", c1=None, c8=80.0, prefill_32k=None,
                     commands={"mac_prepare_rank0": "prep0", "mac_prepare_rank1": "prep1"})
                for k in ("a", "b", "c", "x")]
        payload = dict(ok=True, selected=rows[1], candidates=rows, **extensions)
        flags = ["--vram", "32", "--mac-ram", "96"]
        with patch.object(pages.plan_cmd, "run_plan_cmd", return_value=payload):
            value = pages._plan(self.parser, self.catalog, flags)
            self.assertEqual(pages._json(roundtrip(value)), pages._json(value))
            for key in extensions:
                with patch.dict(payload[key], schema="invalid"):
                    with self.assertRaises(ValueError):
                        pages._plan(self.parser, self.catalog, flags)
        with patch.object(pages.plan_cmd, "run_plan_cmd", return_value={"ok": True, "candidates": rows}):
            self.assertNotIn("plan_decision", pages._plan(self.parser, self.catalog, flags)["payload"])
        err = pages.HybridAFDError("ERR_NO_FEASIBLE_CANDIDATE", "no fit",
                                   details={"plan_decision": dict(decision, selected_id=None, ranked_ids=[])})
        with patch.object(pages.plan_cmd, "run_plan_cmd", side_effect=err):
            self.assertEqual(pages._plan(self.parser, self.catalog, flags)["payload"], err.to_dict())

    def test_digest_columns_round_trip_and_check_member_references(self):
        store = pages.PlanTables()
        with pages.observe_input_hashes(store.observe):
            for i in range(150):
                request = {"placements_sha256": f"{i:064x}", "policy_version": "τ", "slots": i % 9,
                           "cost": 1.25e-8, "overlap": True, "name": 'a"b', "quality": None}
                prediction = {"graph": {"i": i}, "cluster": ["local", 1.0, False]}
                store.add({"request": request, "request_id": pages.compute_inputs_sha256(request),
                           "prediction_inputs_sha256": pages.compute_inputs_sha256(prediction)})
        packed = store.packed()
        self.assertEqual(pages.hydrate_plan_tables(packed), store.tables)
        _, columns = packed[0]
        self.assertIn("placement_column", columns[1])
        self.assertIn("pieces", columns[2])
        for invalid in ([True, 0], [0, 99], [-1, 0], [0, 1]):
            bad = store.packed()
            bad[0][1][1]["placement_column"] = invalid
            with self.assertRaises(ValueError):
                pages.hydrate_plan_tables(bad)
        for invalid in ([False], [-1], [1234567], []):
            columns[2]["rows"][0] = invalid
            with self.assertRaises(ValueError):
                pages.hydrate_plan_tables(packed)

    def test_repeated_placement_digests_remain_addressable(self):
        store = pages.PlanTables()
        with pages.observe_input_hashes(store.observe):
            for i in range(150):
                item = {"placements_sha256": f"{i % 5:064x}", "policy_version": "v1", "slots": i}
                store.add({"request": item, "request_id": pages.compute_inputs_sha256(item)})
        packed = store.packed()
        self.assertIn("placement_column", packed[0][1][1])
        self.assertEqual(pages.hydrate_plan_tables(packed), store.tables)

    def test_lossless_interner_keeps_types_and_rejects_broken_refs(self):
        data = [{"value": v, "more": [v]} for v in [False, 0, 0.0, None, "", [], {}, True, 1, 1.0, [0, 2]]]
        self.assertEqual(pages._json(roundtrip(data)), pages._json(data))
        labels = [{"id": i, "label": "A repeated hardware label" if i % 2 else None} for i in range(64)]
        self.assertEqual(roundtrip(labels), labels)
        with self.assertRaises(ValueError):
            pages.hydrate_plan_tables([[["label"], [{"values": ["a"], "indices": [-1]}]]])
        with self.assertRaises(ValueError):
            pages.hydrate_plan_tables([[["k"], [{"tables": [1], "deltas": []}]]])
        for ref in ([0, 1], [0, -1], [9, 0], [0, True], [0, 0]):
            with self.assertRaises(ValueError):
                pages.decode_plan([[["k"], [[[0, 0]]]]], ref)

    def test_calibration_three_tiers_and_predictor_parity(self):
        recs = {r["receipt_path"]: r for r in self.receipts["hybrid_receipts"]}
        manifest = read(ROOT / MANIFEST)
        entry = next(e for e in manifest["entries"] if e["receipt_path"] in recs and e["ground_truth"].get("base_c1_path"))
        graph = pages.catalog_to_layer_graph(self.catalog.get_model(entry["model_slug"]))
        self.assertGreater(self.cal["receipt_count"], 0)
        for tier in ("arch_fallback", "sku_only", "lock_digest"):
            calculated = self.cal["tiers"][tier]
            self.assertIn(tier, self.pred["verified_pairs_by_tier"])
            overall = calculated["summary"]["overall"]
            self.assertGreater(overall["count"], 0)
            for key in ("count", "hits"):
                self.assertEqual(overall[key], sum(overall[t + "_" + key] for t in ("native", "sim", "unverified")))
            snap = pages._hydrate_snapshot(manifest, entry, tier)
            digests = {"mac0": snap["tuning_digest"]} if snap.get("tuning_digest") else None
            recomputed = pages.predict_benchmark(snap["cluster"], snap["fabric"], graph, pages.AfdTopologyAdapter(),
                                                  dict(entry["candidate"]), tuning_digests=digests, calibration_tier=tier)
            rec = recs[entry["receipt_path"]]
            point = next(p for p in calculated["metrics"]["decode_c1_base"] if p["receipt_id"] == rec["id"])
            self.assertEqual(point["trust_tier"], rec["trust_tier"])
            self.assertEqual(point["predicted"], round(recomputed["decode_c1"]["base"]["tok_s"], 1))
            self.assertEqual(point["inputs_sha256"], snap["inputs_sha256"])
        self.assertGreaterEqual(self.cal["tiers"]["sku_only"]["summary"]["overall"]["coverage_pct"], 85.0)

    def test_staged_planner_reads_evidence_from_its_own_catalog_tree(self):
        original = pages.plan_evidence.REPO_ROOT
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            source = base / "stage"
            stage(source)
            visited = []
            reader = pages.plan_evidence._receipt

            def tracked(path, stamp):
                visited.append(path)
                return reader(path, stamp)

            filtered_cat_dict, active_models = pages._filter_catalog_for_release(source, RELEASE)
            cat = pages.Catalog(filtered_cat_dict, path=source / "models/catalog.json")
            out = base / "work"
            out.mkdir()
            with patch.object(pages.plan_evidence, "_receipt", tracked), \
                 patch.object(pages, "_requests", return_value=REQUESTS[:2]):
                rec_doc, _ = pages._build_receipts_payload(source, out, active_models, release=RELEASE, filtered_cat=cat)
                pages._build_predictions_payload(cat, rec_doc, {}, release=RELEASE)
            self.assertTrue(visited)
            self.assertEqual({path.parent for path in visited},
                             {source.resolve() / "benchmarks" / "receipts"})
        self.assertEqual(pages.plan_evidence.REPO_ROOT, original)

    def test_snapshot_references_and_frozen_digest_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = stage(Path(tmp))
            entry = manifest["entries"][0]
            for field in ("cluster", "fabric", "tuning_digest"):
                snap = entry["frozen_snapshots"]["lock_digest"]
                with patch.dict(snap, {field + "_ref": "missing"}), self.assertRaises(ValueError):
                    pages._hydrate_snapshot(manifest, entry, "lock_digest")
                with patch.dict(snap, {field: {"conflict": True}}), self.assertRaises(ValueError):
                    pages._hydrate_snapshot(manifest, entry, "lock_digest")
            with patch.dict(snap, inputs_sha256="0" * 64), self.assertRaises(ValueError):
                pages._hydrate_snapshot(manifest, entry, "lock_digest")


class PairedDraftTests(unittest.TestCase):
    @staticmethod
    def record():
        def stream(i, tokens):
            return dict(request_sha256=f"{i + 1:064x}", sha256="b" * 64, framed_sha256="c" * 64,
                        verified_stream=True, stream_precision="exact", finish_reason="length",
                        prompt_tokens=11, completion_tokens=tokens)

        cfg = dict(commit="1" * 40, context_len=40960, parallel_slots=8, thinking_mode="off")
        primary = dict(run_config=dict(cfg, drafter_selection="primary", drafts_disabled=False),
                       evidence=dict(raw_sha256="2" * 64), undrafted_control="reference",
                       c1=dict(pooled_tok_s=160, prompts={"p": dict(stream(0, 81), decode_s=0.5)}),
                       concurrency=[dict(concurrency=8, succeeded=8, agg_method="wall", agg_tok_s=80,
                                         wall_s=2, total_out_tokens=160, total_decode_tokens=152,
                                         stream_evidence=[stream(i, 20) for i in range(8)])])
        off = deepcopy(primary)
        off.pop("undrafted_control")
        off["evidence"]["raw_sha256"] = "3" * 64
        off["run_config"].update(drafter_selection="none", drafts_disabled=True)
        off["c1"]["pooled_tok_s"] = 80
        off["c1"]["prompts"]["p"]["decode_s"] = 1
        off["concurrency"][0].update(agg_tok_s=100, wall_s=1.6)
        off["concurrency"][0]["stream_evidence"].reverse()
        primary["controls"] = {"reference": off}
        return dict(fingerprint_schema=2, engine=dict(commit=cfg["commit"], precision="exact"), metrics=primary)

    def test_reversal_is_axis_specific_and_survives_packing(self):
        example = self.record()
        raw = pages.receipt_evidence.pack(example)
        self.assertIn("packed_evidence", raw)
        rec = pages.receipt_evidence.loads(json.dumps(raw))
        primary = rec["metrics"]
        self.assertEqual(pages._paired_draft_effect(rec, primary, 1)["speedup"], 2)
        self.assertEqual(pages._paired_draft_effect(rec, primary, 8)["speedup"], 0.8)
        self.assertIsNone(pages._paired_draft_effect(rec, primary, 4))
        primary["controls"]["reference"]["concurrency"].clear()
        self.assertIsNone(pages._paired_draft_effect(rec, primary, 8))
        self.assertEqual(pages._paired_draft_effect(rec, primary, 1)["speedup"], 2)
        raw["packed_evidence"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            pages.receipt_evidence.loads(json.dumps(raw))

    def test_require_same_slots_engine_streams_and_wall_method(self):
        rec = self.record()
        run = rec["metrics"]
        off = run["controls"]["reference"]
        batch = off["concurrency"][0]
        stream = batch["stream_evidence"][0]
        for obj, key, bad, concurrency in (
            (off["run_config"], "parallel_slots", 4, 8), (off["run_config"], "commit", "4" * 40, 1),
            (off["run_config"], "thinking_mode", "on", 8), (run["run_config"], "drafts_disabled", True, 1),
            (run, "undrafted_control", "missing", 1), (off["c1"], "pooled_tok_s", 0, 1),
            (run, "parity", {"status": "failed"}, 1), (off, "memory", {"swap_delta_mb": 1}, 8),
            (off["c1"]["prompts"]["p"], "exact", False, 1),
            (run["c1"], "pooled_tok_s", 999, 1), (off["c1"]["prompts"]["p"], "sha256", "e" * 64, 1),
            (batch, "agg_method", "span", 8), (batch, "wall_s", 7, 8), (batch, "succeeded", 7, 8),
            (batch, "agg_wall_tok_s", 12, 8), (batch, "total_out_tokens", 161, 8),
            (stream, "request_sha256", "d" * 64, 8), (stream, "framed_sha256", "e" * 64, 8),
            (stream, "stream_precision", "approx", 8), (stream, "verified_stream", False, 8),
            (stream, "request_sha256", batch["stream_evidence"][1]["request_sha256"], 8),
            (stream, "prompt_tokens", 22, 8), (rec, "fingerprint_schema", 1, 1),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: bad}):
                self.assertIsNone(pages._paired_draft_effect(rec, run, concurrency))
        optional = deepcopy(run)
        optional["run_config"]["drafter_selection"] = "dflash2"
        optional["undrafted_control"] = "optional-reference"
        run["opt_in_drafter"] = optional
        self.assertIsNone(pages._paired_draft_effect(rec, optional, 1))
        run["controls"]["optional-reference"] = deepcopy(off)
        self.assertEqual(pages._paired_draft_effect(rec, optional, 8)["control"], "optional-reference")


if __name__ == "__main__":
    unittest.main()
