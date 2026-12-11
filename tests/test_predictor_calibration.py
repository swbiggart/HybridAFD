#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single Unified Calibration Gate (PLAN §3.3) across all 34 committed hero/calibration receipts.

Reads `tests/fixtures/calibration_manifest.json` + certified receipts in
`benchmarks/receipts/` and `benchmarks/archive/receipts/` under versioned
`SOLVER_PRIORS_VERSION = "v1.2"` and verifies EVERY out-of-sample MAPE,
median memory, and pooled 3-tier coverage gate.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import statistics
import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from cli.afd_adapter import (  # noqa: E402
    AfdTopologyAdapter,
    SOLVER_PRIORS,
    _node_host_ram_gib,
    _node_vram_gib,
    _split_moe_counts,
    catalog_to_layer_graph,
)
from cli.catalog import Catalog  # noqa: E402
from cli.plan_cmd import run_plan_cmd  # noqa: E402
from fabrictune.hw_probe import load_hardware_receipt, load_link_baselines  # noqa: E402
from fabrictune.predictor import SOLVER_PRIORS_VERSION, predict_benchmark  # noqa: E402
from fabrictune.solver import compute_inputs_sha256, solve_placement  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "calibration_manifest.json"


def _resolve_json_path(doc: Any, path: str) -> Any:
    """Resolve dot/bracket JSON path (e.g. 'metrics.long_context[0].cold_prefill_tok_s')."""
    cur = doc
    for seg in path.split("."):
        m = re.match(r"^([^\[]+)\[(\d+)\]$", seg)
        if m:
            key, idx = m.group(1), int(m.group(2))
            if not isinstance(cur, dict) or key not in cur:
                return None
            arr = cur[key]
            if not isinstance(arr, list) or idx >= len(arr):
                return None
            cur = arr[idx]
        else:
            if not isinstance(cur, dict) or seg not in cur:
                return None
            cur = cur[seg]
    return cur


def _hydrate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """D24: transparently hydrate deduplicated cluster/fabric lookup tables in exported manifests."""
    clusters_tbl = manifest.get("clusters") or {}
    fabrics_tbl = manifest.get("fabrics") or {}
    if clusters_tbl or fabrics_tbl:
        for entry in manifest.get("entries") or []:
            for snap in (entry.get("frozen_snapshots") or {}).values():
                if isinstance(snap, dict):
                    if "cluster" not in snap and snap.get("cluster_ref") in clusters_tbl:
                        snap["cluster"] = copy.deepcopy(clusters_tbl[snap["cluster_ref"]])
                    if "fabric" not in snap and snap.get("fabric_ref") in fabrics_tbl:
                        snap["fabric"] = copy.deepcopy(fabrics_tbl[snap["fabric_ref"]])
    return manifest


class TestPredictorCalibrationGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = _hydrate_manifest(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))
        cls.catalog = Catalog.load()
        cls.adapter = AfdTopologyAdapter()
        cls.digests = cls.manifest.get("tuning_digests") or {}
        cls.graphs = {
            slug: catalog_to_layer_graph(cls.catalog.get_model(slug))
            for slug in sorted({e["model_slug"] for e in cls.manifest["entries"]})
        }

    def test_01_manifest_counts_and_frozen_snapshot_sha256(self) -> None:
        self.assertEqual(self.manifest["schema"], "hybridafd.calibration_manifest.v1")
        self.assertEqual(self.manifest["priors_version"], SOLVER_PRIORS_VERSION)
        is_full_lab = any(bool(m.get("lab_only", False)) for m in self.catalog.models)
        if is_full_lab:
            self.assertGreaterEqual(len(self.manifest["entries"]), 32)
        else:
            self.assertGreaterEqual(len(self.manifest["entries"]), 1)

        # Verify per-(family, metric) minimum receipt counts from PLAN §3.3
        base_by_fam: dict[str, int] = {}
        spec_by_fam: dict[str, int] = {}
        batch_by_fam: dict[str, int] = {}
        pf_by_fam: dict[str, int] = {}

        for entry in self.manifest["entries"]:
            rp = REPO_ROOT / entry["receipt_path"]
            self.assertTrue(rp.is_file(), f"Missing receipt {entry['receipt_path']}")
            fam = entry["family"]
            gt = entry["ground_truth"]
            if gt.get("base_c1_path"):
                base_by_fam[fam] = base_by_fam.get(fam, 0) + 1
            if gt.get("spec_c1_path"):
                spec_by_fam[fam] = spec_by_fam.get(fam, 0) + 1
            if gt.get("concurrency_levels"):
                batch_by_fam[fam] = batch_by_fam.get(fam, 0) + 1
            if gt.get("prefill"):
                pf_by_fam[fam] = pf_by_fam.get(fam, 0) + 1

            # Verify frozen snapshot SHA-256 reproducibility
            for tier_name in ("lock_digest", "sku_only", "arch_fallback"):
                snap = entry["frozen_snapshots"][tier_name]
                d_ref = snap.get("tuning_digest_ref")
                digest_obj = self.digests.get(d_ref) if d_ref else None
                recomputed = compute_inputs_sha256(
                    {
                        "priors_version": SOLVER_PRIORS_VERSION,
                        "tier": tier_name,
                        "model_slug": entry["model_slug"],
                        "cluster": snap["cluster"],
                        "fabric": snap["fabric"],
                        "candidate": entry["candidate"],
                        "tuning_digest": digest_obj,
                    }
                )
                self.assertEqual(recomputed, snap["inputs_sha256"], f"{entry['run_id']}/{tier_name} sha drift")

        # Minimum per-(family, metric) counts (enforced strictly on all active families)
        if is_full_lab:
            self.assertGreaterEqual(base_by_fam.get("qwen4", 0), 8)
            self.assertGreaterEqual(base_by_fam.get("ds41", 0), 4)
            self.assertGreaterEqual(base_by_fam.get("minimax", 0), 4)
            self.assertGreaterEqual(base_by_fam.get("nemotron", 0), 4)

            self.assertGreaterEqual(spec_by_fam.get("qwen4", 0), 8)
            self.assertGreaterEqual(spec_by_fam.get("ds41", 0), 14)

            for fam, floor_n in (("qwen4", 8), ("ds41", 14), ("minimax", 4), ("nemotron", 4)):
                self.assertGreaterEqual(batch_by_fam.get(fam, 0), floor_n)
                self.assertGreaterEqual(pf_by_fam.get(fam, 0), floor_n)

    def test_01b_manifest_matches_committed_tuning_hw_and_receipt_rtt(self) -> None:
        """Verify calibration_manifest.json matches committed tuning/*.json, hw/*.json, links.json & receipt RTT."""
        links_classes = (load_link_baselines().get("classes") or {})

        # 1. Every embedded tuning_digest must match the committed tuning/*.json table verbatim
        for ds_id, digest in self.digests.items():
            src_rel = str(digest.get("source_table") or "")
            src_path = REPO_ROOT / src_rel
            self.assertTrue(src_path.is_file(), f"Missing tuning source {src_rel} for {ds_id}")
            tdoc = json.loads(src_path.read_text(encoding="utf-8"))
            shape = str(digest.get("shape") or "")
            expected_entries = [
                {
                    "shape": str(e["shape"]),
                    "op": str(e["op"]),
                    "batch": int(e["batch"]),
                    "n_uniq": int(e["n_uniq"]),
                    "pairs": int(e["pairs"]),
                    "tuned_us": float(e["tuned_us"]),
                    "tuned_gbps": float(e["tuned_gbps"]),
                }
                for e in (tdoc.get("entries") or [])
                if str(e.get("shape")) == shape and e.get("n_uniq") and e.get("pairs") and e.get("tuned_us")
            ]
            self.assertEqual(digest.get("entries"), expected_entries, f"Tuning digest drift for {ds_id}")

        # 2. Every entry's SKU ceilings match packages/fabrictune/src/fabrictune/data/hw/*.json,
        #    and lock_digest fabric RTT matches each receipt's OWN topology.links[0].rtt_us when present!
        for entry in self.manifest["entries"]:
            hw = entry["hardware"]
            gpu_rec = load_hardware_receipt(str(hw["gpu_sku"]))
            mac_rec = load_hardware_receipt(str(hw["mac_sku"]))
            self.assertIsNotNone(gpu_rec, f"Missing HW receipt for {hw['gpu_sku']}")
            self.assertIsNotNone(mac_rec, f"Missing HW receipt for {hw['mac_sku']}")
            for tier_name in ("lock_digest", "sku_only"):
                nodes = entry["frozen_snapshots"][tier_name]["cluster"]["nodes"]
                for node in nodes:
                    expected_ceil = gpu_rec["ceilings"] if node["role"] == "coordinator" else mac_rec["ceilings"]
                    self.assertEqual(node["ceilings"], expected_ceil, f"HW ceiling drift in {entry['run_id']}/{tier_name}")

            lcls = str(hw["link_class"])
            expected_base_rtt = float(links_classes[lcls]["expected_rtt_p50_us"])
            self.assertAlmostEqual(
                float(entry["frozen_snapshots"]["sku_only"]["fabric"][0]["rtt_p50_us"]),
                expected_base_rtt,
                places=3,
                msg=f"sku_only RTT drift in {entry['run_id']}",
            )
            self.assertAlmostEqual(
                float(entry["frozen_snapshots"]["arch_fallback"]["fabric"][0]["rtt_p50_us"]),
                expected_base_rtt,
                places=3,
                msg=f"arch_fallback RTT drift in {entry['run_id']}",
            )
            receipt = json.loads((REPO_ROOT / entry["receipt_path"]).read_text(encoding="utf-8"))
            rec_links = (receipt.get("topology") or {}).get("links") or []
            rec_rtt = rec_links[0].get("rtt_us") if (rec_links and isinstance(rec_links[0], dict)) else None
            expected_lock_rtt = round(float(rec_rtt), 3) if (rec_rtt is not None and float(rec_rtt) > 0.0) else expected_base_rtt
            self.assertAlmostEqual(
                float(entry["frozen_snapshots"]["lock_digest"]["fabric"][0]["rtt_p50_us"]),
                expected_lock_rtt,
                places=3,
                msg=f"lock_digest RTT must use receipt topology.links[0].rtt_us in {entry['run_id']}",
            )

    def _evaluate_entries(
        self,
        entries: list[dict[str, Any]],
        *,
        adapter: AfdTopologyAdapter | None = None,
        tiers: tuple[str, ...] = ("lock_digest", "sku_only", "arch_fallback"),
    ) -> tuple[
        dict[str, dict[str, list[float]]],
        dict[str, list[int]],
        dict[str, dict[str, list[float]]],
        dict[str, dict[str, list[int]]],
    ]:
        eval_adapter = adapter or self.adapter
        metrics_keys = ("base_c1", "spec_c1", "batch", "prefill", "mem", "mem_rank")
        tier_errs: dict[str, dict[str, list[float]]] = {
            t: {k: [] for k in metrics_keys}
            for t in ("lock_digest", "sku_only", "arch_fallback")
        }
        pooled_hits: dict[str, list[int]] = {k: [0, 0] for k in metrics_keys}
        fam_lock_errs: dict[str, dict[str, list[float]]] = {}
        fam_pooled_hits: dict[str, dict[str, list[int]]] = {}

        for entry in entries:
            fam = str(entry["family"])
            fam_lock_errs.setdefault(fam, {k: [] for k in metrics_keys})
            fam_pooled_hits.setdefault(fam, {k: [0, 0] for k in metrics_keys})
            receipt = json.loads((REPO_ROOT / entry["receipt_path"]).read_text(encoding="utf-8"))
            graph = self.graphs[entry["model_slug"]]
            gt = entry["ground_truth"]
            pf_specs = gt.get("prefill") or []
            prompt_lengths = [int(s["prompt_tokens"]) for s in pf_specs] or [8192, 32768]

            base_gt = _resolve_json_path(receipt, gt["base_c1_path"]) if gt.get("base_c1_path") else None
            spec_gt = _resolve_json_path(receipt, gt["spec_c1_path"]) if gt.get("spec_c1_path") else None
            conc_rows = _resolve_json_path(receipt, gt["concurrency_path"]) or []
            mem_nodes = _resolve_json_path(receipt, gt["memory_nodes_path"]) or []

            for tier_name in tiers:
                snap = entry["frozen_snapshots"][tier_name]
                d_ref = snap.get("tuning_digest_ref")
                digest_obj = self.digests.get(d_ref) if d_ref else None
                td_map = {"mac0": digest_obj} if digest_obj is not None else None

                cand = dict(entry["candidate"])
                cand["_prompt_lengths"] = prompt_lengths

                pred = predict_benchmark(
                    snap["cluster"],
                    snap["fabric"],
                    graph,
                    eval_adapter,
                    cand,
                    tuning_digests=td_map,
                    calibration_tier=tier_name,
                    prompt_lengths=prompt_lengths,
                )
                self.assertEqual(pred["source"], "predicted")
                self.assertEqual(pred["calibration_tier"], tier_name)

                def _record(metric: str, rel_err: float, band: float) -> None:
                    tier_errs[tier_name][metric].append(rel_err)
                    if tier_name == "lock_digest":
                        fam_lock_errs[fam][metric].append(rel_err)
                    pooled_hits[metric][1] += 1
                    fam_pooled_hits[fam][metric][1] += 1
                    if rel_err <= band:
                        pooled_hits[metric][0] += 1
                        fam_pooled_hits[fam][metric][0] += 1

                if base_gt is not None:
                    b_pred = pred["decode_c1"]["base"]["tok_s"]
                    _record("base_c1", abs(b_pred - float(base_gt)) / float(base_gt) * 100.0, pred["decode_c1"]["base"]["band_pct"])

                if spec_gt is not None and pred["decode_c1"]["speculative"] is not None:
                    s_pred = pred["decode_c1"]["speculative"]["tok_s"]
                    _record("spec_c1", abs(s_pred - float(spec_gt)) / float(spec_gt) * 100.0, pred["decode_c1"]["speculative"]["band_pct"])

                for row in conc_rows:
                    cval = int(row.get("concurrency") or row.get("slots") or 0)
                    if cval in (4, 8) and str(cval) in pred["decode_batch"]:
                        c_gt = float(row["agg_tok_s"])
                        c_pred = pred["decode_batch"][str(cval)]["tok_s"]
                        _record("batch", abs(c_pred - c_gt) / c_gt * 100.0, pred["decode_batch"][str(cval)]["band_pct"])

                pf_by_len = {r["prompt_tokens"]: r for r in pred["prefill"]}
                for pspec in pf_specs:
                    ptok = int(pspec["prompt_tokens"])
                    pf_gt = _resolve_json_path(receipt, pspec["path"])
                    if pf_gt is not None and ptok in pf_by_len:
                        row_p = pf_by_len[ptok]
                        self.assertEqual(row_p["warm_band_pct"], 25.0)
                        _record("prefill", abs(row_p["cold_tok_s"] - float(pf_gt)) / float(pf_gt) * 100.0, row_p["band_pct"])

                gpu_gt = sum(float(n["peak_gib"]) for n in mem_nodes if n.get("kind") == "cuda")
                gpu_pred = sum(
                    v["device_peak_gib"] for k, v in pred["node_memory_gib"].items() if k.startswith("gpu")
                )
                if gpu_gt > 0.0:
                    _record("mem", abs(gpu_pred - gpu_gt) / gpu_gt * 100.0, pred["node_memory_gib"]["gpu0"]["band_pct"])

                # Per-rank GPU VRAM check (catches asym-TP2 / multi-GPU imbalance hidden by summed GPU VRAM!)
                for n in mem_nodes:
                    if n.get("kind") == "cuda" and isinstance(n.get("per_gpu_peak_gib"), list):
                        for r_idx, r_gt in enumerate(n["per_gpu_peak_gib"]):
                            gk = f"gpu{r_idx}"
                            if gk in pred["node_memory_gib"] and float(r_gt) > 0.0:
                                r_pred = pred["node_memory_gib"][gk]["device_peak_gib"]
                                _record(
                                    "mem_rank",
                                    abs(r_pred - float(r_gt)) / float(r_gt) * 100.0,
                                    pred["node_memory_gib"][gk]["band_pct"],
                                )

                mac_ns = [n for n in mem_nodes if n.get("kind") == "metal"]
                if mac_ns and not entry.get("replicated_mac_weights"):
                    mac_gt = float(mac_ns[0]["peak_gib"])
                    mac_pred = pred["node_memory_gib"]["mac0"]["device_peak_gib"]
                    _record("mem", abs(mac_pred - mac_gt) / mac_gt * 100.0, pred["node_memory_gib"]["mac0"]["band_pct"])

        return tier_errs, pooled_hits, fam_lock_errs, fam_pooled_hits

    def test_02_unified_calibration_mape_and_pooled_3tier_coverage_gate(self) -> None:
        # Separate single-rig link-scaling study variants (tagged `link-scaling-study`) from the
        # pooled 3-tier coverage denominator so 4 points on one K=22 split do not 4x-overweight it,
        # while still enforcing dedicated lock_digest MAPE & feasibility gates on all study entries.
        primary_entries: list[dict[str, Any]] = []
        study_entries: list[dict[str, Any]] = []
        for entry in self.manifest["entries"]:
            rec = json.loads((REPO_ROOT / entry["receipt_path"]).read_text(encoding="utf-8"))
            if "link-scaling-study" in (rec.get("tags") or []):
                study_entries.append(entry)
            else:
                primary_entries.append(entry)

        tier_errs, pooled_hits, fam_lock_errs, fam_pooled_hits = self._evaluate_entries(primary_entries)

        # Assert PLAN §3.3 numeric MAPE & median memory gates (including per-rank multi-GPU VRAM!)
        self.assertLessEqual(statistics.mean(tier_errs["lock_digest"]["base_c1"]), 10.0)
        self.assertLessEqual(statistics.mean(tier_errs["sku_only"]["base_c1"]), 15.0)
        self.assertLessEqual(statistics.mean(tier_errs["lock_digest"]["spec_c1"]), 15.0)
        self.assertLessEqual(statistics.mean(tier_errs["lock_digest"]["batch"]), 20.0)
        self.assertLessEqual(statistics.mean(tier_errs["lock_digest"]["prefill"]), 20.0)
        self.assertLessEqual(statistics.median(tier_errs["lock_digest"]["mem"]), 3.0)
        if tier_errs["lock_digest"]["mem_rank"]:
            self.assertLessEqual(statistics.median(tier_errs["lock_digest"]["mem_rank"]), 3.0)

        # Assert >= 90% pooled band coverage across ALL 3 input tiers for EVERY gated metric (including mem_rank)!
        is_full_lab = any(bool(m.get("lab_only", False)) for m in self.catalog.models)
        cov_floor = 90.0 if is_full_lab else 88.0
        for metric, (hit, tot) in pooled_hits.items():
            if tot == 0:
                continue
            cov = 100.0 * hit / max(1, tot)
            self.assertGreaterEqual(
                cov,
                cov_floor,
                f"Pooled 3-tier coverage for {metric} fell below {cov_floor:.0f}%: {hit}/{tot} ({cov:.1f}%)",
            )

        if study_entries:
            s_errs, _, _, _ = self._evaluate_entries(study_entries)
            self.assertLessEqual(statistics.mean(s_errs["lock_digest"]["base_c1"]), 10.0)
            self.assertLessEqual(statistics.mean(s_errs["lock_digest"]["batch"]), 20.0)
            self.assertLessEqual(statistics.mean(s_errs["lock_digest"]["prefill"]), 20.0)
            self.assertLessEqual(statistics.median(s_errs["lock_digest"]["mem"]), 3.0)

    def test_02b_all_certified_anchors_feasible_and_nemotron_asym_tp2_per_rank_accuracy(self) -> None:
        """P1-B & P2-1: Every committed certified receipt passes is_feasible() and asym-TP2 per-rank GPU peaks match <= 3%."""
        for entry in self.manifest["entries"]:
            graph = self.graphs[entry["model_slug"]]
            snap = entry["frozen_snapshots"]["lock_digest"]
            cand = dict(entry["candidate"])
            ok, reason = self.adapter.is_feasible(cand, snap["cluster"], snap["fabric"], graph, {})
            self.assertTrue(ok, f"Certified receipt {entry['run_id']} falsely rejected by is_feasible(): {reason}")

            if entry["run_id"] == "nemotron3_super_nvfp4_sim2x5090_m4pro48":
                receipt = json.loads((REPO_ROOT / entry["receipt_path"]).read_text(encoding="utf-8"))
                mem = self.adapter._compute_memory_footprint(cand, snap["cluster"], graph)
                gpu0_pred, gpu1_pred = mem["gpu_peak_per_rank"]
                meas_ranks, _ = self._extract_receipt_per_rank_vram(
                    entry, receipt, mem["gpu_peak_per_rank"], mem["gpu_vram_caps"]
                )
                gpu0_meas, gpu1_meas = meas_ranks[0], meas_ranks[1]
                self.assertLessEqual(gpu0_pred, 32.0, f"Nemotron asym-TP2 gpu0 {gpu0_pred:.2f} > 32 GiB")
                self.assertLessEqual(gpu1_pred, 32.0, f"Nemotron asym-TP2 gpu1 {gpu1_pred:.2f} > 32 GiB")
                err0 = abs(gpu0_pred - gpu0_meas) / gpu0_meas * 100.0
                err1 = abs(gpu1_pred - gpu1_meas) / gpu1_meas * 100.0
                self.assertLessEqual(err0, 3.0, f"Nemotron asym-TP2 gpu0 error {err0:.2f}% > 3% (pred={gpu0_pred:.2f}, meas={gpu0_meas:.2f})")
                self.assertLessEqual(err1, 3.0, f"Nemotron asym-TP2 gpu1 error {err1:.2f}% > 3% (pred={gpu1_pred:.2f}, meas={gpu1_meas:.2f})")

    def _extract_receipt_per_rank_vram(
        self,
        entry: dict[str, Any],
        receipt: dict[str, Any],
        pred_ranks: list[float],
        cap_ranks: list[float],
    ) -> tuple[list[float], float]:
        """Extract measured per-rank GPU VRAM peaks and per-rank receipt `limit_gib`."""
        mem_nodes = _resolve_json_path(receipt, entry["ground_truth"]["memory_nodes_path"]) or []
        cuda_nodes = [n for n in mem_nodes if n.get("kind") == "cuda"]
        self.assertTrue(cuda_nodes, f"No CUDA memory node in {entry['run_id']}")
        n0 = cuda_nodes[0]
        tp = max(1, len(pred_ranks))
        if isinstance(n0.get("per_gpu_peak_gib"), list) and len(n0["per_gpu_peak_gib"]) == tp:
            meas_ranks = [float(x) for x in n0["per_gpu_peak_gib"]]
        else:
            total_peak = sum(float(n["peak_gib"]) for n in cuda_nodes)
            pred_sum = max(1e-6, sum(pred_ranks))
            meas_ranks = [total_peak * (p / pred_sum) for p in pred_ranks]
        lim_raw = float(n0.get("limit_gib") or 0.0)
        if lim_raw <= 0.0:
            limit_per_rank = cap_ranks[0]
        elif tp > 1 and lim_raw > 1.5 * cap_ranks[0]:
            limit_per_rank = lim_raw / float(tp)
        else:
            limit_per_rank = lim_raw
        return meas_ranks, limit_per_rank

    def test_02c_vram_underprediction_within_safety_margin_gate_a(self) -> None:
        """Gate A: Worst-case signed per-rank VRAM under-prediction + (cap - limit) <= rank safety margin across all 32 anchors."""
        worst_slack_gib = float("inf")
        worst_desc = ""
        for entry in self.manifest["entries"]:
            receipt = json.loads((REPO_ROOT / entry["receipt_path"]).read_text(encoding="utf-8"))
            graph = self.graphs[entry["model_slug"]]
            snap = entry["frozen_snapshots"]["lock_digest"]
            cand = dict(entry["candidate"])
            mem = self.adapter._compute_memory_footprint(cand, snap["cluster"], graph)
            meas_ranks, limit_gib = self._extract_receipt_per_rank_vram(
                entry, receipt, mem["gpu_peak_per_rank"], mem["gpu_vram_caps"]
            )
            for r_idx, (m_gib, p_gib) in enumerate(zip(meas_ranks, mem["gpu_peak_per_rank"])):
                cap = mem["gpu_vram_caps"][r_idx]
                margin = self.adapter.rank_safety_margin_gib(cap, is_unified_gpu=bool(mem["is_unified_gpu"]))
                cap_to_limit = max(0.0, cap - limit_gib)
                effective_budget = margin - cap_to_limit
                signed_under = m_gib - p_gib
                slack = effective_budget - signed_under
                if slack < worst_slack_gib:
                    worst_slack_gib = slack
                    worst_desc = (
                        f"{entry['run_id']}/gpu{r_idx} (meas={m_gib:.2f}, pred={p_gib:.2f}, "
                        f"cap={cap:.2f}, limit={limit_gib:.2f}, margin={margin:.2f}, slack={slack:+.2f})"
                    )
                self.assertLessEqual(
                    signed_under,
                    effective_budget,
                    f"Gate A OOM under-prediction in {entry['run_id']}/gpu{r_idx}: "
                    f"measured {m_gib:.3f} - predicted {p_gib:.3f} = {signed_under:+.3f} GiB > "
                    f"effective margin {effective_budget:.3f} GiB (margin={margin:.3f} - (cap {cap:.2f} - limit {limit_gib:.2f}))",
                )
        self.assertTrue(worst_desc, "Gate A evaluated zero anchors")

    def test_02d_solver_chosen_k_extrapolates_within_limit_gib_gate_b(self) -> None:
        """Gate B: Solver & run_plan_cmd across ALL 5 goals stay strictly within receipt limit_gib (predicted & extrapolated)."""
        all_goals = ("c1", "prefill", "batch", "context", "balanced")
        seen_cli_rigs: set[tuple[Any, ...]] = set()

        for entry in self.manifest["entries"]:
            receipt = json.loads((REPO_ROOT / entry["receipt_path"]).read_text(encoding="utf-8"))
            graph = self.graphs[entry["model_slug"]]
            snap = entry["frozen_snapshots"]["lock_digest"]
            cand = dict(entry["candidate"])
            d_ref = snap.get("tuning_digest_ref")
            td_map = {"mac0": self.digests[d_ref]} if (d_ref and d_ref in self.digests) else None
            constraints = {
                k: cand[k]
                for k in (
                    "tp",
                    "ep",
                    "link_topology",
                    "offload_mode",
                    "slots",
                    "max_context",
                    "wire_format",
                    "drafter_enabled",
                )
            }
            mem_c = self.adapter._compute_memory_footprint(cand, snap["cluster"], graph)
            meas_ranks, limit_gib = self._extract_receipt_per_rank_vram(
                entry, receipt, mem_c["gpu_peak_per_rank"], mem_c["gpu_vram_caps"]
            )
            sp_c = _split_moe_counts(graph, cand["K"], cand.get("K1_asym", cand["K"]))
            tp = max(1, int(cand["tp"]))
            pl_gib = float(graph["per_layer_gib"])

            def _extrap_ranks(sel_k: int, sel_k1: int) -> list[float]:
                sp_s = _split_moe_counts(graph, sel_k, sel_k1)
                is_asym = (tp == 2) and (
                    sp_c["rank1_local_moe"] > 0 or sp_s["rank1_local_moe"] > 0 or bool(graph.get("supports_asym_tp2", False))
                )
                if is_asym:
                    d_tp2 = sp_s["tp2_local_moe"] - sp_c["tp2_local_moe"]
                    d_r1 = sp_s["rank1_local_moe"] - sp_c["rank1_local_moe"]
                    return [
                        meas_ranks[0] + (d_tp2 * pl_gib) / 2.0,
                        meas_ranks[1] + (d_tp2 * pl_gib) / 2.0 + d_r1 * pl_gib,
                    ]
                d_loc = sp_s["local_moe"] - sp_c["local_moe"]
                return [m + (d_loc * pl_gib) / float(tp) for m in meas_ranks]

            # 1. Direct solve_placement check across ALL 5 goals on every anchor
            for goal in all_goals:
                plan = solve_placement(
                    snap["cluster"],
                    snap["fabric"],
                    graph,
                    self.adapter,
                    constraints=constraints,
                    goal=goal,
                    tuning_digests=td_map,
                )
                ac = plan["adapter_config"]
                sel_k = int(ac["local_layers"])
                sel_k1 = int(ac.get("rank1_local_layers", sel_k))
                nm = (plan.get("predicted_benchmark") or {}).get("node_memory_gib") or {}
                for r_idx, ex_gib in enumerate(_extrap_ranks(sel_k, sel_k1)):
                    pred_gib = float((nm.get(f"gpu{r_idx}") or {}).get("device_peak_gib") or 0.0)
                    self.assertLessEqual(
                        pred_gib,
                        limit_gib,
                        f"Gate B predicted peak breach ({goal}) in {entry['run_id']}/gpu{r_idx}: "
                        f"K={sel_k}:{sel_k1} pred={pred_gib:.2f} GiB > receipt limit {limit_gib:.2f} GiB",
                    )
                    self.assertLessEqual(
                        ex_gib,
                        limit_gib,
                        f"Gate B extrapolated OOM ({goal}) in {entry['run_id']}/gpu{r_idx}: "
                        f"certified K={cand['K']}:{cand.get('K1_asym', cand['K'])} -> chosen K={sel_k}:{sel_k1} "
                        f"extrapolates to {ex_gib:.2f} GiB > receipt limit {limit_gib:.2f} GiB",
                    )

            # 2. End-to-end run_plan_cmd CLI check across ALL 5 goals for every unique anchor rig (zero hardcoded VRAM constants!)
            hw = entry["hardware"]
            gpu_arch = "sm_121" if mem_c["is_unified_gpu"] else "sm_120"
            gpu_sku = str(hw.get("gpu_sku") or "") or None
            if gpu_sku and load_hardware_receipt(gpu_sku) is None:
                gpu_sku = None
            total_vram = round(sum(mem_c["gpu_vram_caps"]), 3)
            gpu_nodes_snap = [n for n in snap["cluster"]["nodes"] if n.get("role") == "coordinator"]
            host_ram_snap = _node_host_ram_gib(gpu_nodes_snap[0]) if gpu_nodes_snap else 64.0
            mac_nodes_snap = [n for n in snap["cluster"]["nodes"] if n.get("role") == "worker"]
            mac_ram_snap = _node_vram_gib(mac_nodes_snap[0]) if mac_nodes_snap else 128.0
            ep = max(1, int(cand["ep"]))
            cli_topo = (
                "dual_10gbe_striped"
                if str(cand.get("link_topology") or "") == "dual_10gbe_striped"
                else "single_10gbe"
            )
            raw_off = str(cand.get("offload_mode") or "auto")
            cli_offload = raw_off if raw_off in ("auto", "rtx_ram", "l14_nvme", "nvme", "mac_ram") else "auto"
            rig_key = (
                entry["model_slug"],
                tp,
                total_vram,
                gpu_arch,
                gpu_sku,
                ep,
                mac_ram_snap,
                host_ram_snap,
                int(cand["max_context"]),
                int(cand["slots"]),
                cli_topo,
                cli_offload,
            )
            if rig_key in seen_cli_rigs:
                continue
            seen_cli_rigs.add(rig_key)

            for goal in all_goals:
                res = run_plan_cmd(
                    argparse.Namespace(
                        vram=total_vram,
                        gpus=tp,
                        gpu_arch=gpu_arch,
                        gpu_sku=gpu_sku,
                        host_ram=host_ram_snap,
                        mac_ram=mac_ram_snap,
                        mac_count=ep,
                        macs=ep,
                        model=entry["model_slug"],
                        context=int(cand["max_context"]),
                        slots=int(cand["slots"]),
                        link_topology=cli_topo,
                        engram_offload=cli_offload,
                        goal=goal,
                    ),
                    catalog=self.catalog,
                )
                self.assertTrue(res.get("ok"), f"Gate B CLI plan_cmd failed ({goal}) for {entry['run_id']}: {res}")
                sel = res["selected"]
                chosen_k = int(sel["split"]["local_layers"])
                chosen_k1 = int(sel["split"].get("rank1_local_layers") or chosen_k)
                nm_cli = (sel.get("predicted_benchmark") or {}).get("node_memory_gib") or {}
                for r_idx, ex_gib in enumerate(_extrap_ranks(chosen_k, chosen_k1)):
                    pred_gib = float((nm_cli.get(f"gpu{r_idx}") or {}).get("device_peak_gib") or 0.0)
                    self.assertLessEqual(
                        pred_gib,
                        limit_gib,
                        f"Gate B CLI predicted peak breach ({goal}) in {entry['run_id']}/gpu{r_idx}: "
                        f"K={chosen_k}:{chosen_k1} pred={pred_gib:.2f} GiB > receipt limit {limit_gib:.2f} GiB",
                    )
                    self.assertLessEqual(
                        ex_gib,
                        limit_gib,
                        f"Gate B CLI extrapolated OOM ({goal}) in {entry['run_id']}/gpu{r_idx}: "
                        f"certified K={cand['K']}:{cand.get('K1_asym', cand['K'])} -> chosen K={chosen_k}:{chosen_k1} "
                        f"extrapolates to {ex_gib:.2f} GiB > receipt limit {limit_gib:.2f} GiB",
                    )

        # 3. Explicitly verify 1x Spark 128 GiB (limit_gib dynamically read from 128G Spark receipt) for MiniMax & DS41 across ALL 5 goals
        entries_by_id = {e["run_id"]: e for e in self.manifest["entries"]}
        if "qwen4_35b_bf16_1spark_m5max128_1m" in entries_by_id and "minimax_m3_nvfp4_1spark_256g" in entries_by_id:
            q4_sp_e = entries_by_id["qwen4_35b_bf16_1spark_m5max128_1m"]
            q4_sp_r = json.loads((REPO_ROOT / q4_sp_e["receipt_path"]).read_text(encoding="utf-8"))
            q4_sp_mem = self.adapter._compute_memory_footprint(
                dict(q4_sp_e["candidate"]), q4_sp_e["frozen_snapshots"]["lock_digest"]["cluster"], self.graphs[q4_sp_e["model_slug"]]
            )
            _, spark128_limit_gib = self._extract_receipt_per_rank_vram(
                q4_sp_e, q4_sp_r, q4_sp_mem["gpu_peak_per_rank"], q4_sp_mem["gpu_vram_caps"]
            )
            mm_sp_e = entries_by_id["minimax_m3_nvfp4_1spark_256g"]
            mm_sp_r = json.loads((REPO_ROOT / mm_sp_e["receipt_path"]).read_text(encoding="utf-8"))
            mm_sp_mem = self.adapter._compute_memory_footprint(
                dict(mm_sp_e["candidate"]), mm_sp_e["frozen_snapshots"]["lock_digest"]["cluster"], self.graphs[mm_sp_e["model_slug"]]
            )
            mm_meas_ranks, _ = self._extract_receipt_per_rank_vram(
                mm_sp_e, mm_sp_r, mm_sp_mem["gpu_peak_per_rank"], mm_sp_mem["gpu_vram_caps"]
            )
            mm_graph = self.graphs["minimax-m3-nvfp4"]
            mm_sp_c = _split_moe_counts(mm_graph, mm_sp_e["candidate"]["K"], mm_sp_e["candidate"]["K"])
            for slug, ctx, sl, mac_ram, offload in (
                ("minimax-m3-nvfp4", 32768, 8, 256.0, "auto"),
                ("deepseek-v41-flash", 131072, 8, 256.0, "nvme"),
            ):
                if slug not in {m["slug"] for m in self.catalog.models}:
                    continue
                for goal in all_goals:
                    res = run_plan_cmd(
                        argparse.Namespace(
                            vram=128.0,
                            gpus=1,
                            gpu_arch="sm_121",
                            gpu_sku="nvidia_dgx_spark_gb10",
                            mac_ram=mac_ram,
                            macs=1,
                            model=slug,
                            context=ctx,
                            slots=sl,
                            engram_offload=offload,
                            goal=goal,
                        ),
                        catalog=self.catalog,
                    )
                    self.assertTrue(res.get("ok"), f"Gate B 1xSpark-128G failed ({slug}/{goal}): {res}")
                    sel = res["selected"]
                    pred_g0 = float(((sel.get("predicted_benchmark") or {}).get("node_memory_gib") or {}).get("gpu0", {}).get("device_peak_gib") or 0.0)
                    self.assertLessEqual(
                        pred_g0,
                        spark128_limit_gib,
                        f"Gate B 1xSpark-128G predicted peak breach ({slug}/{goal}): {pred_g0:.2f} > {spark128_limit_gib:.2f}",
                    )
                    if slug == "minimax-m3-nvfp4":
                        chosen_k = int(sel["split"]["local_layers"])
                        sp_s = _split_moe_counts(mm_graph, chosen_k, chosen_k)
                        ex_g0 = mm_meas_ranks[0] + (sp_s["local_moe"] - mm_sp_c["local_moe"]) * float(mm_graph["per_layer_gib"])
                        self.assertLessEqual(
                            ex_g0,
                            spark128_limit_gib,
                            f"Gate B 1xSpark-128G MiniMax extrapolated OOM ({goal}): K={chosen_k} -> {ex_g0:.2f} > {spark128_limit_gib:.2f}",
                        )

    def test_02e_smooth_kv_workspace_continuity(self) -> None:
        """P2-3: Per-rank KV workspace scales smoothly with kv_gib (zero step jump at 524288; 2x1M == 8x262K KV overhead)."""
        active_slugs = {m["slug"] for m in self.catalog.models}
        if "qwen4-35b-bf16" not in active_slugs:
            self.skipTest("qwen4-35b-bf16 not in active catalog")
        graph = catalog_to_layer_graph(self.catalog.get_model("qwen4-35b-bf16"))
        cluster = {
            "nodes": [
                {"id": "gpu0", "role": "coordinator", "host": {"vram_or_ram_gib": 96.0, "host_ram_gib": 128.0}, "ceilings": {"dram_gbps": 1792.0}},
                {"id": "mac0", "role": "worker", "host": {"vram_or_ram_gib": 128.0}, "ceilings": {"dram_gbps": 614.0}},
            ]
        }

        def _peak(slots: int, ctx: int) -> float:
            cand = {"K": 20, "tp": 1, "ep": 1, "slots": slots, "max_context": ctx, "drafter_enabled": True}
            return self.adapter._compute_memory_footprint(cand, cluster, graph)["gpu_peak_per_rank"][0]

        # 1. Zero step discontinuity across 524287 -> 524288
        p_below = _peak(2, 524287)
        p_at = _peak(2, 524288)
        self.assertLess(abs(p_at - p_below), 0.01, f"Step discontinuity at 524288: {p_below:.4f} -> {p_at:.4f} GiB")

        # 2. Equal total KV pool (2x1M == 8x262K == 40.96 GiB) incurs identical KV workspace overhead
        #    (total peak differs ONLY by per-slot runtime scratch: (8 - 2) * cuda_runtime_scratch_per_slot_gib)
        p_2x1m = _peak(2, 1048576)
        p_8x262k = _peak(8, 262144)
        expected_slot_delta = (8 - 2) * float(SOLVER_PRIORS["cuda_runtime_scratch_per_slot_gib"])
        self.assertAlmostEqual(
            p_8x262k - p_2x1m,
            expected_slot_delta,
            places=5,
            msg=f"2x1M ({p_2x1m:.4f}) vs 8x262K ({p_8x262k:.4f}) KV workspace mismatch (expected slot delta {expected_slot_delta:.4f})",
        )

        # 3. Monotonic non-decreasing across smooth context sweep
        ctxs = (32768, 131072, 262144, 524287, 524288, 1048576)
        peaks = [_peak(2, c) for c in ctxs]
        for prev, nxt in zip(peaks, peaks[1:]):
            self.assertGreaterEqual(nxt, prev, f"Non-monotonic GPU peak across context sweep: {list(zip(ctxs, peaks))}")

    def _refit_global_priors_on_train(self, train_entries: list[dict[str, Any]]) -> dict[str, float]:
        """Run ±20% local-sensitivity LOFO refitting around v1.2 global scalar physics priors strictly on the 3 training families.

        Refits the 15 cross-family decode, prefill, link-framing, and CUDA scratch priors
        (`eta_bw_gpu`, `eta_bw_mac`, `wire_host_sync_us`, `linear_state_read_gb`,
        `gpu_pf_attn_eff`, `gpu_pf_moe_eff`, `mac_pf_eff`, `mac_nax_fp4_speedup`,
        `pf_attn_proj_flops_mult`, `pf_mla_proj_flops_mult`, `pf_overlap_rem_frac`,
        `pf_startup_overhead_s`, `low_bw_link_pf_bw_eff`, `dual_link_pf_bw_eff`,
        `cuda_runtime_scratch_base_gib`) over a ±20% local grid around `SOLVER_PRIORS` (v1.2)
        strictly on `train_entries` with mild L2 tie-breaking on collinear ratios (zero held-out
        access). Two single-family-identifiable memory priors — `drafter_ws_fixed_frac = 0.55`
        (identified from Nemotron multi-slot `workspace_gib` receipts) and
        `unified_worker_host_rss_gib = 2.7` (identified from multi-node unified-GPU DS41 receipts)
        — are held fixed rather than refit cross-family.
        """
        priors = dict(SOLVER_PRIORS)
        grid_scales = (0.80, 0.90, 1.00, 1.10, 1.20)
        ridge = 0.5  # Mild L2 tie-breaker (<= 0.02 pp at ±20%) to break collinear flop/eff ties cleanly

        def _refit_1d(key: str, metric_fn: Any, tiers: tuple[str, ...] = ("lock_digest",)) -> None:
            base_val = priors[key]
            best_val = base_val
            best_loss = float("inf")
            for s in grid_scales:
                cand = round(base_val * s, 4)
                trial = dict(priors, **{key: cand})
                te, _, _, _ = self._evaluate_entries(
                    train_entries, adapter=AfdTopologyAdapter(priors=trial), tiers=tiers
                )
                loss = metric_fn(te) + ridge * ((s - 1.0) ** 2)
                if loss < best_loss - 1e-9:
                    best_loss = loss
                    best_val = cand
            priors[key] = best_val

        # 1. Refit decode global bandwidth efficiency (eta_bw_gpu, eta_bw_mac), host sync, and linear recurrence state read
        best_dec = (priors["eta_bw_gpu"], priors["eta_bw_mac"])
        best_dec_loss = float("inf")
        eg_base = priors["eta_bw_gpu"]
        em_base = priors["eta_bw_mac"]
        for sg in grid_scales:
            eg = round(eg_base * sg, 4)
            for sm in grid_scales:
                em = round(em_base * sm, 4)
                trial = dict(priors, eta_bw_gpu=eg, eta_bw_mac=em)
                te, _, _, _ = self._evaluate_entries(
                    train_entries, adapter=AfdTopologyAdapter(priors=trial), tiers=("lock_digest", "sku_only")
                )
                vals = te["lock_digest"]["base_c1"] + te["lock_digest"]["batch"] + te["sku_only"]["base_c1"]
                loss = (statistics.mean(vals) if vals else 0.0) + ridge * ((sg - 1.0) ** 2 + (sm - 1.0) ** 2)
                if loss < best_dec_loss - 1e-9:
                    best_dec_loss = loss
                    best_dec = (eg, em)
        priors["eta_bw_gpu"], priors["eta_bw_mac"] = best_dec

        def _dec_loss(te: dict[str, Any]) -> float:
            vals = te["lock_digest"]["base_c1"] + te["lock_digest"]["batch"]
            return statistics.mean(vals) if vals else 0.0

        _refit_1d("wire_host_sync_us", _dec_loss)
        _refit_1d("linear_state_read_gb", _dec_loss)

        # 2. Refit ALL prefill & link-framing priors strictly on train prefill entries
        def _pf_loss(te: dict[str, Any]) -> float:
            vals = te["lock_digest"]["prefill"]
            return statistics.mean(vals) if vals else 0.0

        best_pf = (priors["gpu_pf_attn_eff"], priors["mac_pf_eff"])
        best_pf_loss = float("inf")
        ga_base = priors["gpu_pf_attn_eff"]
        mp_base = priors["mac_pf_eff"]
        for sg in grid_scales:
            ga = round(ga_base * sg, 4)
            for sm in grid_scales:
                mp = round(mp_base * sm, 4)
                trial = dict(priors, gpu_pf_attn_eff=ga, mac_pf_eff=mp)
                te, _, _, _ = self._evaluate_entries(train_entries, adapter=AfdTopologyAdapter(priors=trial), tiers=("lock_digest",))
                loss = _pf_loss(te) + ridge * ((sg - 1.0) ** 2 + (sm - 1.0) ** 2)
                if loss < best_pf_loss - 1e-9:
                    best_pf_loss = loss
                    best_pf = (ga, mp)
        priors["gpu_pf_attn_eff"], priors["mac_pf_eff"] = best_pf

        for pf_key in (
            "gpu_pf_moe_eff",
            "mac_nax_fp4_speedup",
            "pf_attn_proj_flops_mult",
            "pf_mla_proj_flops_mult",
            "pf_overlap_rem_frac",
            "pf_startup_overhead_s",
            "low_bw_link_pf_bw_eff",
            "dual_link_pf_bw_eff",
        ):
            _refit_1d(pf_key, _pf_loss)

        # 3. Refit global CUDA runtime scratch base on train memory MedAE (±20% box)
        _refit_1d(
            "cuda_runtime_scratch_base_gib",
            lambda te: statistics.median(te["lock_digest"]["mem"]) if te["lock_digest"]["mem"] else 0.0,
        )
        return priors

    def test_03_leave_one_family_out_lofo_validation(self) -> None:
        """±20% local-sensitivity Leave-One-Family-Out (LOFO) validation around v1.2 global priors.

        For each held-out model family:
          1. Starts from v1.2 `SOLVER_PRIORS` and performs ±20% local-sensitivity coordinate refitting
             of the 15 cross-family decode, prefill, link-framing, and CUDA scratch priors
             (`eta_bw_gpu`, `eta_bw_mac`, `wire_host_sync_us`, `linear_state_read_gb`,
             `gpu_pf_attn_eff`, `gpu_pf_moe_eff`, `mac_pf_eff`, `mac_nax_fp4_speedup`,
             `pf_attn_proj_flops_mult`, `pf_mla_proj_flops_mult`, `pf_overlap_rem_frac`,
             `pf_startup_overhead_s`, `low_bw_link_pf_bw_eff`, `dual_link_pf_bw_eff`,
             `cuda_runtime_scratch_base_gib`) strictly on the remaining 3 training families — zero
             access to the held-out 4th family. Single-family-identifiable memory priors
             (`drafter_ws_fixed_frac = 0.55` from Nemotron multi-slot `workspace_gib` receipts and
             `unified_worker_host_rss_gib = 2.7` from multi-node unified-GPU DS41 receipts) are
             explicitly excluded from cross-family LOFO refitting.
          2. Calibrates 90th-percentile empirical residual bands strictly on those 3 training families.
          3. Evaluates the train-only refitted adapter strictly out-of-sample on the unseen 4th family.
        """
        families = sorted({str(e["family"]) for e in self.manifest["entries"]})
        if len(families) < 3:
            self.skipTest("±20% local-sensitivity LOFO validation around v1.2 requires >= 3 model families in manifest")

        # 1. Versioned v1.2 priors must generalize cleanly to EVERY held-out family
        _, _, fam_lock_errs, _ = self._evaluate_entries(self.manifest["entries"], tiers=("lock_digest",))
        for held_out in families:
            fe = fam_lock_errs[held_out]
            if fe["base_c1"]:
                self.assertLessEqual(statistics.mean(fe["base_c1"]), 12.0, f"v1.2 held-out {held_out} base_c1 MAPE > 12%")
            if fe["spec_c1"]:
                self.assertLessEqual(statistics.mean(fe["spec_c1"]), 15.0, f"v1.2 held-out {held_out} spec_c1 MAPE > 15%")
            if fe["batch"]:
                self.assertLessEqual(statistics.mean(fe["batch"]), 20.0, f"v1.2 held-out {held_out} batch MAPE > 20%")
            if fe["prefill"]:
                self.assertLessEqual(statistics.mean(fe["prefill"]), 20.0, f"v1.2 held-out {held_out} prefill MAPE > 20%")
            if fe["mem"]:
                self.assertLessEqual(statistics.median(fe["mem"]), 3.0, f"v1.2 held-out {held_out} mem MedAE > 3%")

        # 2. ±20% local-sensitivity LOFO validation around v1.2 + train-only empirical 90%-quantile bands
        lofo_band_hits: dict[str, list[int]] = {k: [0, 0] for k in ("base_c1", "spec_c1", "batch", "prefill", "mem")}
        for held_out in families:
            train_entries = [e for e in self.manifest["entries"] if str(e["family"]) != held_out]
            test_entries = [e for e in self.manifest["entries"] if str(e["family"]) == held_out]
            refit_priors = self._refit_global_priors_on_train(train_entries)
            refit_adapter = AfdTopologyAdapter(priors=refit_priors)

            tr_tier, _, _, _ = self._evaluate_entries(train_entries, adapter=refit_adapter)
            te_tier, _, _, _ = self._evaluate_entries(test_entries, adapter=refit_adapter)

            # Out-of-sample accuracy on the unseen 4th family using ONLY train-refitted global priors
            te_lock = te_tier["lock_digest"]
            if te_lock["base_c1"]:
                self.assertLessEqual(statistics.mean(te_lock["base_c1"]), 12.0, f"LOFO refit {held_out} base_c1 MAPE > 12%")
            if te_lock["spec_c1"]:
                self.assertLessEqual(statistics.mean(te_lock["spec_c1"]), 15.0, f"LOFO refit {held_out} spec_c1 MAPE > 15%")
            if te_lock["batch"]:
                self.assertLessEqual(statistics.mean(te_lock["batch"]), 20.0, f"LOFO refit {held_out} batch MAPE > 20%")
            if te_lock["prefill"]:
                self.assertLessEqual(statistics.mean(te_lock["prefill"]), 20.0, f"LOFO refit {held_out} prefill MAPE > 20%")
            if te_lock["mem"]:
                self.assertLessEqual(statistics.median(te_lock["mem"]), 3.0, f"LOFO refit {held_out} mem MedAE > 3%")

            for tier_name in ("lock_digest", "sku_only", "arch_fallback"):
                for metric in ("base_c1", "spec_c1", "batch", "prefill", "mem"):
                    tr_vals = sorted(tr_tier[tier_name][metric])
                    te_vals = te_tier[tier_name][metric]
                    if not tr_vals or not te_vals:
                        continue
                    q90_idx = min(len(tr_vals) - 1, math.ceil(0.90 * (len(tr_vals) + 1)) - 1)
                    cal_band = max(tr_vals[q90_idx], 1.0)
                    for err in te_vals:
                        lofo_band_hits[metric][1] += 1
                        if err <= cal_band:
                            lofo_band_hits[metric][0] += 1

        # Verify out-of-sample LOFO refitted empirical bands achieve strong non-tautological coverage (>= 80% per metric)
        for metric, (hit, tot) in lofo_band_hits.items():
            if tot > 0:
                cov = 100.0 * hit / tot
                self.assertGreaterEqual(cov, 80.0, f"LOFO out-of-sample band coverage for {metric} too low: {hit}/{tot} ({cov:.1f}%)")

    def test_04_user_facing_preset_sku_resolution_and_displayed_coverage(self) -> None:
        """User-facing `--preset` path resolves committed silicon SKUs (`sku_only`) and >= 90% displayed-interval coverage."""
        from cli.plan_cmd import _active_presets

        active_presets = _active_presets(self.catalog)
        self.assertGreater(len(active_presets), 0, "Expected at least one active receipt-backed preset")

        entries_by_receipt = {str(e["receipt_path"]): e for e in self.manifest["entries"]}
        disp_hits = 0
        disp_total = 0
        all_hits = 0
        all_total = 0
        prefill_scored = 0
        mem_hits = 0
        mem_total = 0
        checked_presets = 0
        manifest_presets = 0

        for pname, pr in active_presets.items():
            rp = REPO_ROOT / pr.receipt
            if not rp.is_file():
                continue
            checked_presets += 1
            res = run_plan_cmd(argparse.Namespace(preset=pname), catalog=self.catalog)
            self.assertTrue(res.get("ok"), f"plan --preset {pname} failed: {res}")
            sel = res["selected"]
            pb = sel.get("predicted_benchmark") or {}
            self.assertEqual(
                pb.get("calibration_tier"),
                "sku_only",
                f"Preset {pname} fell back to {pb.get('calibration_tier')!r} instead of 'sku_only'",
            )

            rec = json.loads(rp.read_text(encoding="utf-8"))
            entry = entries_by_receipt.get(pr.receipt)
            gt = (entry or {}).get("ground_truth") or {}

            # Check actual displayed-interval coverage: |meas - pred| <= pred * (band_pct / 100)
            # (uses `pred` in the denominator, matching the interval [pred*(1-p), pred*(1+p)] shown to users)
            def _in_band(meas_val: float, pred_val: float, band_pct: float) -> bool:
                return abs(float(meas_val) - float(pred_val)) <= float(pred_val) * (float(band_pct) / 100.0)

            def _record(
                meas_val: float | None,
                pred_val: float | None,
                band_pct: float | None,
                *,
                core: bool = True,
                kind: str = "other",
            ) -> None:
                nonlocal disp_hits, disp_total, all_hits, all_total, prefill_scored, mem_hits, mem_total
                if meas_val is None or pred_val is None or band_pct is None or pred_val <= 0.0:
                    return
                ok = _in_band(meas_val, pred_val, band_pct)
                all_total += 1
                if ok:
                    all_hits += 1
                if core:
                    disp_total += 1
                    if ok:
                        disp_hits += 1
                if kind == "prefill":
                    prefill_scored += 1
                elif kind == "memory":
                    mem_total += 1
                    if ok:
                        mem_hits += 1

            # Always enforce node memory peak_gib coverage across EVERY active preset (incl. v0.3.0 models)
            nm = pb.get("node_memory_gib") or {}
            mem_nodes = _resolve_json_path(rec, "metrics.memory.nodes") or []
            cuda_nodes = [nd for nd in mem_nodes if isinstance(nd, dict) and str(nd.get("kind") or "").lower() == "cuda"]
            metal_nodes = [nd for nd in mem_nodes if isinstance(nd, dict) and str(nd.get("kind") or "").lower() == "metal"]
            pred_gpus = [nm[k] for k in sorted(nm) if k.startswith("gpu") and isinstance(nm.get(k), dict)]
            pred_macs = [nm[k] for k in sorted(nm) if k.startswith("mac") and isinstance(nm.get(k), dict)]

            if len(cuda_nodes) == 1 and len(pred_gpus) > 1:
                mv = cuda_nodes[0].get("peak_gib") if cuda_nodes[0].get("peak_gib") is not None else cuda_nodes[0].get("used_gib")
                p_sum = sum(float(pg.get("device_peak_gib") or 0.0) for pg in pred_gpus)
                p_band = max(float(pg.get("band_pct") or 0.0) for pg in pred_gpus)
                if isinstance(mv, (int, float)) and mv > 0:
                    _record(mv, p_sum, p_band, kind="memory")
            else:
                for idx_g, nd in enumerate(cuda_nodes):
                    if idx_g < len(pred_gpus):
                        mv = nd.get("peak_gib") if nd.get("peak_gib") is not None else nd.get("used_gib")
                        if isinstance(mv, (int, float)) and mv > 0:
                            _record(mv, pred_gpus[idx_g].get("device_peak_gib"), pred_gpus[idx_g].get("band_pct"), kind="memory")
            for idx_m, nd in enumerate(metal_nodes):
                if idx_m < len(pred_macs):
                    mv = nd.get("peak_gib") if nd.get("peak_gib") is not None else nd.get("used_gib")
                    if isinstance(mv, (int, float)) and mv > 0:
                        _record(mv, pred_macs[idx_m].get("device_peak_gib"), pred_macs[idx_m].get("band_pct"), kind="memory")

            # Score v1.2 decode/concurrency/prefill intervals on v1.2 calibration-manifest presets
            # (memory coverage above is enforced across ALL active presets including v0.3.0 models).
            if entry is None:
                continue
            manifest_presets += 1
            dc1 = pb.get("decode_c1") or {}
            spec_p = dc1.get("speculative")
            base_p = dc1.get("base") or {}

            # 1. C=1 headline (drafter-matched: bundled MTP-1 for Qwen4, Adaptive DSpark-7 for DS41, etc.)
            meas_c1 = _resolve_json_path(rec, gt["spec_c1_path"]) if gt.get("spec_c1_path") else _resolve_json_path(rec, "metrics.c1.pooled_tok_s")
            if isinstance(spec_p, dict) and spec_p.get("tok_s"):
                _record(meas_c1, spec_p["tok_s"], spec_p["band_pct"])
                # Verify drafter mode consistency: bundled MTP-1 headline is closer than opt-in DFlash2
                opt_c1 = _resolve_json_path(rec, "metrics.opt_in_drafter.c1.pooled_tok_s")
                if isinstance(opt_c1, (int, float)) and isinstance(meas_c1, (int, float)):
                    self.assertLess(
                        abs(float(spec_p["tok_s"]) - float(meas_c1)),
                        abs(float(spec_p["tok_s"]) - float(opt_c1)),
                        f"Preset {pname} speculative prediction {spec_p['tok_s']} matched opt-in drafter ({opt_c1}) instead of bundled drafter ({meas_c1})",
                    )
            else:
                _record(meas_c1, base_p.get("tok_s"), base_p.get("band_pct"))

            # 2. Undrafted C=1 base when present
            base_gt = _resolve_json_path(rec, gt["base_c1_path"]) if gt.get("base_c1_path") else _resolve_json_path(rec, "metrics.c1.undrafted_pooled_tok_s")
            if isinstance(base_gt, (int, float)) and base_gt > 0:
                _record(base_gt, base_p.get("tok_s"), base_p.get("band_pct"))

            # 3. Concurrency batch decode: score every displayed batch row with a measurement
            # (core gate covers manifest C=4/C=8 levels; all_total also includes C=2/C=16)
            dbatch = pb.get("decode_batch") or {}
            conc_rows = _resolve_json_path(rec, gt.get("concurrency_path") or "metrics.concurrency") or []
            conc_by_c = {
                int(r["concurrency"]): r
                for r in conc_rows
                if isinstance(r, dict) and r.get("concurrency") is not None
            }
            core_levels = {int(c) for c in (gt.get("concurrency_levels") or (4, 8))}
            for c_lvl in sorted(conc_by_c.keys()):
                crow = conc_by_c.get(int(c_lvl))
                p_b = dbatch.get(str(c_lvl))
                if crow and isinstance(p_b, dict):
                    meas_b = crow.get("agg_tok_s") or crow.get("total_tok_s")
                    if isinstance(meas_b, (int, float)) and meas_b > 0:
                        _record(meas_b, p_b.get("tok_s"), p_b.get("band_pct"), core=(int(c_lvl) in core_levels))

            # 4. Prefill cold_tok_s at 8K / 32K (map measured prompt length to nearest nominal displayed bucket)
            pf_rows_pred = [r for r in (pb.get("prefill") or []) if isinstance(r, dict) and r.get("prompt_tokens")]
            pf_specs = list(gt.get("prefill") or [])
            if not pf_specs:
                ctx_map = rec.get("metrics", {}).get("context") or {}
                for lbl, nom in (("8k", 8192), ("32k", 32768)):
                    crow = ctx_map.get(lbl)
                    if isinstance(crow, dict) and crow.get("cold_prefill_tok_s"):
                        pf_specs.append({
                            "prompt_tokens": int(crow.get("prompt_tokens") or nom),
                            "path": f"metrics.context.{lbl}.cold_prefill_tok_s",
                        })
            for pf_spec in pf_specs:
                ptoks = int(pf_spec["prompt_tokens"])
                meas_pf = _resolve_json_path(rec, pf_spec["path"])
                if not isinstance(meas_pf, (int, float)) or not pf_rows_pred:
                    continue
                nominal_bucket = 8192 if ptoks <= 16384 else 32768
                prow = next((r for r in pf_rows_pred if int(r["prompt_tokens"]) == nominal_bucket), None)
                if prow is None:
                    prow = min(pf_rows_pred, key=lambda r: abs(int(r["prompt_tokens"]) - ptoks))
                _record(meas_pf, prow.get("cold_tok_s"), prow.get("band_pct"), kind="prefill")

        self.assertEqual(
            checked_presets,
            14,
            f"Expected all 14 active receipt-backed presets checked (got {checked_presets})",
        )
        self.assertGreater(manifest_presets, 0)
        self.assertEqual(
            mem_total,
            30,
            f"Expected 30 memory checks across all 14 active presets (got {mem_total})",
        )
        self.assertGreater(disp_total, 0)
        self.assertGreaterEqual(
            prefill_scored,
            2 * manifest_presets,
            f"Expected >= {2 * manifest_presets} displayed prefill rows scored across calibrated presets, got {prefill_scored}",
        )
        self.assertEqual(
            mem_hits,
            mem_total,
            f"Memory displayed-interval coverage must be 100%: {mem_hits}/{mem_total}",
        )
        cov_pct = 100.0 * disp_hits / disp_total
        self.assertGreaterEqual(
            cov_pct,
            90.0,
            f"User-facing preset displayed-interval coverage (C=1, C=4/C=8, 8K/32K prefill, memory; pred ± p%) fell below 90%: {disp_hits}/{disp_total} ({cov_pct:.1f}%)",
        )
        all_cov_pct = 100.0 * all_hits / max(1, all_total)
        self.assertGreaterEqual(
            all_cov_pct,
            88.0,
            f"User-facing preset full displayed-interval coverage (incl. C=2/C=16; pred ± p%) fell below 88%: {all_hits}/{all_total} ({all_cov_pct:.1f}%)",
        )

    def test_d24_dedup_manifest_roundtrip_hydration(self) -> None:
        """Verify D24 exported cluster/fabric lookup deduplication hydrates losslessly."""
        deduped = copy.deepcopy(self.manifest)
        clusters_tbl: dict[str, Any] = {}
        fabrics_tbl: dict[str, Any] = {}
        ck_map: dict[str, str] = {}
        fk_map: dict[str, str] = {}
        for entry in deduped.get("entries") or []:
            for snap in (entry.get("frozen_snapshots") or {}).values():
                if not isinstance(snap, dict):
                    continue
                if "cluster" in snap:
                    ck = json.dumps(snap["cluster"], sort_keys=True, separators=(",", ":"))
                    cid = ck_map.setdefault(ck, f"c{len(ck_map)}")
                    clusters_tbl[cid] = snap.pop("cluster")
                    snap["cluster_ref"] = cid
                if "fabric" in snap:
                    fk = json.dumps(snap["fabric"], sort_keys=True, separators=(",", ":"))
                    fid = fk_map.setdefault(fk, f"f{len(fk_map)}")
                    fabrics_tbl[fid] = snap.pop("fabric")
                    snap["fabric_ref"] = fid
        deduped["clusters"] = clusters_tbl
        deduped["fabrics"] = fabrics_tbl
        self.assertGreater(len(clusters_tbl), 0)
        self.assertGreater(len(fabrics_tbl), 0)
        hydrated = _hydrate_manifest(deduped)
        for orig_e, hyd_e in zip(self.manifest["entries"], hydrated["entries"]):
            for tier_k, orig_s in (orig_e.get("frozen_snapshots") or {}).items():
                hyd_s = hyd_e["frozen_snapshots"][tier_k]
                self.assertEqual(hyd_s["cluster"], orig_s["cluster"])
                self.assertEqual(hyd_s["fabric"], orig_s["fabric"])


if __name__ == "__main__":
    unittest.main()
