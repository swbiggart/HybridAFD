# SPDX-License-Identifier: Apache-2.0
"""Exercise the same read-only parser and planner used by the static builder."""
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from cli.afd_adapter import AfdTopologyAdapter, build_offline_cluster_and_fabric, catalog_to_layer_graph, schema_bridge
from cli.catalog import Catalog, parse_layer_mask_spec, resolve_effective_local_layers
from cli.errors import HybridAFDError
from cli.main import build_parser, main
from cli.plan_cmd import DUAL_LINK_TOPOLOGIES, PHYSICS_GOALS, format_plan_human, run_plan_cmd
from cli.schemas import PLAN_DECISION_SCHEMA
from fabrictune.predictor import predict_benchmark
from fabrictune.solver import select_sibling_pool, solve_placement


class PlanDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = Catalog.load()
        cls.parser = build_parser()

    def plan(self, *args):
        return run_plan_cmd(self.parser.parse_args(["plan", *args]), catalog=self.cat)

    def partition(self, result, code=None):
        d = result["plan_decision"]
        self.assertEqual(result["decision"], d)
        self.assertEqual(d["schema"], PLAN_DECISION_SCHEMA)
        self.assertEqual(d["code"], code)
        self.assertRegex(d["request_id"], "^[a-f0-9]{64}$")
        ids = d["ranked_ids"] + list(d["rejections"]) + d["unranked"]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertCountEqual(ids, [r["model"] for r in result["candidates"]])
        self.assertEqual(d["selected_id"], d["ranked_ids"][0] if d["ranked_ids"] else None)
        self.assertEqual(d["fallback_id"], d["ranked_ids"][1] if len(d["ranked_ids"]) > 1 else None)
        for name, reason in d["rejections"].items():
            self.assertEqual(d["exclusion_details"][name]["constraints"][0]["reason"], reason)
        json.dumps(result, allow_nan=False)
        return d

    def test_objective_goals_and_exact_topology(self):
        ids = set()
        for goal in PHYSICS_GOALS:
            result = self.plan("--vram", "32", "--mac-ram", "96", "--goal", goal)
            d = self.partition(result)
            ids.add(d["request_id"])
            self.assertEqual(d["selected_id"], result["selected"]["model"])
            self.assertEqual(d["request"]["hardware"]["gpu_arch"], "sm_120")
            for row in result["candidates"]:
                if not row["fits"]:
                    continue
                sp, topo = row["split"], row["topology"]
                n = sp["backbone_layers"]
                self.assertEqual(sorted(topo["local"] + topo["remote"]), list(range(n)))
                self.assertEqual(set(topo["local"]), parse_layer_mask_spec(topo["local_mask"], n))
                self.assertEqual(len(topo["local_moe"]), sp["local_moe_layers"])
                self.assertEqual(len(topo["remote_moe"]), sp["remote_layers"])
                self.assertEqual(row["storage"]["mac"]["copies"], 1)
                self.assertIsNone(row["storage"]["mac"]["download_bytes"])
                self.assertGreaterEqual(row["headroom"]["gpu_gib"], -.05)
                room = row["headroom"]
                delta = room["extra_context_tokens_per_slot_estimate"]
                if delta is not None:
                    self.assertLessEqual(sp["context_tokens"] + delta, room["model_context_limit"])
                    self.assertLessEqual(delta, room["extra_kv_tokens_estimate"] // sp["slots"])
                if sp["slots"] < 8:
                    self.assertIsNone(row["evidence"]["c8_agg_tok_s"]["value"])
                if sp["context_tokens"] < 32768:
                    self.assertIsNone(row["evidence"]["prefill_32k_tok_s"]["value"])
        self.assertEqual(len(ids), len(PHYSICS_GOALS))
        result = self.plan("--vram", "32", "--mac-ram", "96")
        self.assertEqual(result, self.plan("--vram", "32", "--mac-ram", "96"))
        self.assertIn(result["plan_decision"]["request_id"], ids)

    def test_placement_graph_variants_and_offload_boundary(self):
        base = "--model deepseek-v41-flash --vram 32 --mac-ram 512 --mac-count 2 --local-layers 0".split()
        for link in (*sorted(DUAL_LINK_TOPOLOGIES), "single_10gbe"):
            result = self.plan(*base, "--link-topology", link)
            self.partition(result)
            row = result["selected"]
            topology = row["topology"]
            self.assertEqual(topology["local"], [])
            self.assertEqual(topology["links"], ["coord-mac0", "coord-mac1" if link in DUAL_LINK_TOPOLOGIES else "mac0-mac1"])
            self.assertEqual(row["storage"]["mac"]["copies"], 2)
            self.assertEqual(row["resolved_offload"], "nvme")
        result = self.plan(*base, "--host-ram", "220")
        self.assertEqual(result["selected"]["resolved_offload"], "rtx_ram")
        slugs = {m["slug"] for m in self.cat.public_models()}
        if "nemotron-3-super-120b-nvfp4" in slugs:
            row = self.plan(*("--model nemotron-3-super-120b-nvfp4 --vram 64 --gpus 2 --mac-ram 48 "
                               "--local-layers 33 --rank1-local-layers 61").split())["selected"]
            self.assertEqual(row["topology"]["rank1_only"], list(range(33, 61)))
            self.assertEqual(row["topology"]["local"], list(range(61)))
            self.assertIsNone(row["headroom"]["extra_kv_tokens_estimate"])
        if "inkling2-mini-nvfp4" in slugs:
            row = self.plan(*"--model inkling2-mini-nvfp4 --vram 32 --mac-ram 96 --local-layers 12".split())["selected"]
            self.assertNotEqual(row["topology"]["local"], list(range(12)))
            self.assertIn("--local-layer-mask " + row["topology"]["local_mask"], row["commands"]["gpu_serve"])
        if "inkling2-small-nvfp4" in slugs:
            for link in ("single_10gbe", "dual_25gbe_striped"):
                row = self.plan(*"--model inkling2-small-nvfp4 --vram 96 --mac-ram 256 --mac-count 2".split(),
                                "--link-topology", link)["selected"]
                model = self.cat.get_model(row["model"])
                for command in row["commands"].values():
                    parsed = self.parser.parse_args(command.split()[1:])
                    eff = resolve_effective_local_layers(model, parsed.local_layers, parsed.local_layer_mask)
                    self.assertEqual(eff["local_layer_indices"], row["topology"]["local"])

    def test_standalone_quality_and_unsupported_constraints(self):
        args = "--standalone mac --mac-ram 512".split()
        for flags in ("--goal batch", "--min-tok-s 30", "--gpus 2", "--mac-count 2", "--link-topology single_10gbe"):
            with self.subTest(flags=flags), self.assertRaises(HybridAFDError) as raised:
                self.plan(*args, *flags.split())
            self.assertEqual(raised.exception.code, "ERR_INVALID_ARGS")
        out = self.plan(*args, "--min-quality", "tier_a")
        d = self.partition(out)
        self.assertEqual(out["selected"]["quality_tier"], "tier_a")
        self.assertIn("quality_floor", d["rejections"].values())
        self.assertEqual(d["request"]["gpus"], 0)
        with self.assertRaises(HybridAFDError) as raised:
            self.plan(*args, "--min-quality", "tier_a", "--model", "minimax-m3-nvfp4")
        self.assertEqual(raised.exception.code, "ERR_NO_FEASIBLE_CANDIDATE")

    def test_standalone_counts_only_routed_experts(self):
        heterogeneous = 0
        for device, capacity in (("mac", ("--mac-ram", "512")), ("gpu", ("--vram", "96"))):
            result = self.plan("--standalone", device, *capacity)
            for row in result["candidates"]:
                if not row.get("fits"):
                    continue
                placement, split = row["topology"], row["split"]
                self.assertEqual(split["local_moe_layers"], len(placement["local_moe"]))
                self.assertEqual(split["local_layers"], len(placement["local"]))
                self.assertEqual(split["remote_layers"], 0)
                heterogeneous += len(placement["local_moe"]) < len(placement["local"])
        self.assertGreater(heterogeneous, 0)

    def test_memory_only_and_structured_failures(self):
        result = self.plan("--standalone", "mac", "--mac-ram", "512")
        d = self.partition(result)
        self.assertEqual(d["basis"], "standalone_memory")
        self.assertEqual(d["scores"][d["selected_id"]], max(d["scores"].values()))
        self.assertEqual(result["selected"]["topology"]["links"], [])
        self.assertIsNone(result["selected"]["evidence"]["c1_tok_s"]["value"])
        for query, expected in [
            ("--vram 1 --mac-ram 1", "ERR_VRAM_CAP"),
            ("--standalone mac --mac-ram 1", "ERR_MAC_MEMORY_CAP"),
            ("--standalone mac --mac-ram 512 --min-ctx 99999999", "ERR_NO_FEASIBLE_CANDIDATE"),
            ("--vram 96 --mac-ram 512 --min-tok-s 99999 --min-ctx 999999", "ERR_NO_FEASIBLE_CANDIDATE"),
        ]:
            with self.assertRaises(HybridAFDError) as raised:
                self.plan(*query.split())
            err = raised.exception
            self.assertEqual(err.code, expected)
            d = self.partition(err.details, expected)
            if "--min-tok-s" in query:
                self.assertTrue(d["near_misses"])
                self.assertLessEqual(len(d["near_misses"]), 3)
                for slug in d["near_misses"]:
                    reasons = [v["reason"] for v in d["exclusion_details"][slug]["constraints"]]
                    self.assertEqual(reasons, ["speed_floor", "context_floor"])

    def test_ergo_presets_keep_both_links(self):
        for preset, count in (("2x-rtx6000-512g-ergo-k16", 1), ("2x-rtx6000-2x512g-ergo-k9-1m", 2)):
            with self.subTest(preset=preset):
                result = self.plan("--preset", preset)
                request = result["plan_decision"]["request"]
                row = result["selected"]
                self.assertEqual(request["link_class"], "tb5_pcie_100gbe")
                self.assertEqual(request["hardware"]["link_topology"], "single_100gbe")
                self.assertEqual(row["hardware"]["mac_count"], count)
                self.assertEqual(row["hardware"]["ep_transport"], "rdma" if count == 2 else None)
                self.assertEqual("--rdma-peer" in row["commands"]["mac_worker"], count == 2)

    def test_preset_reference_is_not_an_axis_measurement(self):
        result = self.plan("--list-presets")
        for entry in result["presets"]:
            with self.subTest(preset=entry["name"]):
                self.assertEqual(entry["scope"], "preset_reference")
                self.assertIs(type(entry["simulated"]), bool)
                payload = self.plan("--preset", entry["name"])
                row = payload["selected"]
                self.assertIs(row["performance"]["simulated"], entry["simulated"])
                if entry["simulated"]:
                    self.assertIn("SIM preset reference", format_plan_human(payload))
                for axis in row["evidence"].values():
                    if axis["source"] in ("sim", "measured"):
                        self.assertIn("identity", axis)
                        self.assertIn("guards", axis)

    def test_precedence_and_strict_floor_boundary(self):
        def sibling(name, speed):
            return dict(repo_id="family", model_id=name, quality_tier="tier_" + name, active_c1_tok_s=speed)
        rows = [sibling("a", 75), sibling("b", 100), sibling("d", 150)]
        pool, excluded = select_sibling_pool(rows)
        self.assertEqual([r["model_id"] for r in pool], ["a"])
        self.assertEqual(excluded["d"]["reason"], "compressed_guard")
        rows[0]["active_c1_tok_s"] -= .001
        self.assertEqual(select_sibling_pool(rows)[0][0]["model_id"], "b")
        self.assertEqual(select_sibling_pool(rows, allow_compressed=True)[0][0]["model_id"], "d")
        self.assertEqual(len(select_sibling_pool(rows, all_quants=True, min_quality="tier_b")[0]), 2)

    def test_byo_scores_floors_and_unranked_are_disjoint(self):
        from tests.test_pareto_ranking import _synthetic_byo_registry

        if "qwen4-35b-bf16" not in {m["slug"] for m in self.cat.public_models()}:
            self.skipTest("requires two ranked families")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"scores.json"
            registry = _synthetic_byo_registry()
            path.write_text(json.dumps(schema_bridge(registry)))
            base = ["--vram", "96", "--mac-ram", "512", "--intelligence-file", str(path), "--min-tok-s"]
            for goal in ("pareto", "intelligence", "balanced_iq"):
                result = self.plan(*base, "0", "--goal", goal)
                d = self.partition(result)
                self.assertEqual(d["selected_id"], result["pareto"]["winner"]["model_id"])
                self.assertTrue(d["unranked_reasons"])
                self.assertNotIn(str(path), json.dumps(result))
            points = sorted(r["floor_checked_tok_s"] for r in result["pareto"]["ranked_candidates"])
            floor = str((points[0] + points[-1]) / 2)
            result = self.plan(*base, floor, "--goal", "pareto")
            self.assertIn("speed_floor", self.partition(result)["rejections"].values())
            for detail in result["pareto"]["exclusions"].values():
                if detail["reason"] == "speed_floor":
                    self.assertEqual(detail["constraints"][0]["mode"], "lower_band")
            point = self.plan(*base, floor, "--goal", "pareto", "--floor-mode", "point")
            self.assertNotEqual(result["plan_decision"]["request_id"], self.partition(point)["request_id"])
            registry["models"][next(iter(registry["models"]))]["scores"]["coding"] = "NaN"
            path.write_text(json.dumps(registry))
            with self.assertRaises(HybridAFDError) as raised:
                self.plan(*base, "0", "--goal", "pareto", "--iq-domain", "coding")
            self.assertNotIn("plan_decision", raised.exception.details)

    def test_numeric_and_role_validation_reach_cli_and_api(self):
        for key, value in [("vram", float("inf")), ("min_tok_s", float("nan")), ("context", 2.5),
                           ("slots", True), ("min_ctx", -1), ("host_ram", 10**400), ("iq_weight", -1),
                           ("gpu_sku", "apple_m5_ultra_80c"), ("mac_sku", "nvidia_rtx_5090")]:
            args = self.parser.parse_args("plan --vram 32 --mac-ram 96".split())
            setattr(args, key, value)
            with self.subTest(key=key), self.assertRaises(HybridAFDError) as raised:
                run_plan_cmd(args, catalog=self.cat)
            self.assertEqual(raised.exception.code, "ERR_INVALID_ARGS")
        query = "plan --vram 32 --mac-ram 96 --min-tok-s nan --json".split()
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(query), 2)
        self.assertEqual(json.loads(out.getvalue())["code"], "ERR_INVALID_ARGS")

    def test_real_prediction_and_lock_roundtrip(self):
        model = self.cat.get_model("deepseek-v41-flash")
        cluster, fabric, _ = build_offline_cluster_and_fabric(vram_gib=96, mac_ram_gib=512, gpu_count=1, mac_count=1)
        graph, adapter = catalog_to_layer_graph(model), AfdTopologyAdapter()
        cons = {"slots": 8, "max_context": 32768}
        candidate = next(iter(adapter.enumerate(cluster, fabric, graph, cons)))
        for key, value in (("prefill_pass_rows", 1.5), ("expert_occupancy", True), ("slots", float("inf")),
                           ("expert_occupancy", float("nan")), ("prefill_pass_rows", 10**400)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                predict_benchmark(cluster, fabric, graph, adapter, dict(candidate, **{key: value}))
            with self.assertRaises(ValueError):
                solve_placement(cluster, fabric, graph, adapter, constraints=dict(cons, **{key: value}))
        metrics = adapter.evaluate(candidate, cluster, fabric, graph)
        for bad in (dict(decode_batch_tok_s={"8": True}), dict(prefill_by_prompt={8192: {"cold_tok_s": "NaN"}}),
                    dict(max_slots=1.25), dict(node_memory_gib={"a": {"host_rss_gib": float("inf")}}),
                    dict(theoretical_bound={"expert_occupancy": False})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                predict_benchmark(cluster, fabric, graph, adapter, candidate, evaluated_metrics={**metrics, **bad})
        lock = schema_bridge(solve_placement(cluster, fabric, graph, adapter, constraints=cons))
        lock["adapter_config"]["model_slug"] = model["slug"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"lock.json"
            path.write_text(json.dumps(lock))
            result = self.plan("--lock", str(path))
            self.assertNotIn(str(path), json.dumps(result))
            self.assertEqual(self.partition(result)["selected_id"], model["slug"])
            for flags in ("--vram 32 --mac-ram 512", "--mac-count 2", "--gpus 2", "--model qwen4-35b-fp8"):
                with self.assertRaises(HybridAFDError) as raised:
                    self.plan("--lock", str(path), *flags.split())
                self.assertEqual(raised.exception.code, "ERR_INVALID_ARGS")
            for case in ("missing", "duplicate", "dangling", "nan", "role", "tuning"):
                bad = copy.deepcopy(lock)
                if case == "missing":
                    del bad["nodes"][0]["host"]["vram_or_ram_gib"]
                elif case == "duplicate":
                    bad["nodes"].append(bad["nodes"][0])
                elif case == "dangling":
                    bad["links"][0]["dst"] = "absent"
                elif case == "nan":
                    bad["links"][0]["rtt_p50_us"] = float("nan")
                elif case == "tuning":
                    bad["nodes"][-1]["tuning_digest"] = dict(entries=[dict(n_uniq=1, pairs=2, tuned_us=True)])
                else:
                    bad["nodes"][0]["role"] = "worker"
                path.write_text(json.dumps(bad))
                with self.subTest(case=case), self.assertRaises(HybridAFDError) as raised:
                    self.plan("--lock", str(path))
                self.assertEqual(raised.exception.code, "ERR_CONFIG_NOT_FOUND")
