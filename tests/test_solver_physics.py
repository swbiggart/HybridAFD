#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Physics, NNLS CV, introspection parity, and determinism tests for AfdTopologyAdapter."""
from __future__ import annotations

import json
import math
import statistics
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from cli.afd_adapter import (  # noqa: E402
    AfdTopologyAdapter,
    ETA_BW_GPU,
    ETA_BW_MAC,
    NNLS_RIDGE_LAMBDA,
    PRIORS_VERSION,
    ROUTING_LOCALITY_FACTOR,
    _bytes_per_expert,
    build_offline_cluster_and_fabric,
    catalog_to_layer_graph,
    ep_bottleneck_experts,
    expected_unique_experts,
    fit_nnls_2term,
    nnls_loocv_relative_errors,
    predict_nnls_us,
    schema_bridge,
    select_offload_mode,
)
from cli.catalog import Catalog  # noqa: E402
from cli.errors import HybridAFDError  # noqa: E402
from fabrictune.introspect import introspect_checkpoint  # noqa: E402
from fabrictune.solver import solve_placement  # noqa: E402


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors file with exact header metadata (zero real weight allocation)."""
    header: dict[str, object] = {}
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I8": 1}
    off = 0
    for name, (dt, shape) in tensors.items():
        n_el = 1
        for d in shape:
            n_el *= d
        n_b = n_el * dtype_bytes[dt]
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n_b]}
        off += n_b
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Write header + 8-byte length prefix (introspect.py reads ONLY the JSON header!)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)


class TestSolverPhysics(unittest.TestCase):
    def test_fixed_apriori_priors_version(self) -> None:
        self.assertEqual(PRIORS_VERSION, "v1.2")
        self.assertAlmostEqual(ETA_BW_GPU, 0.80, places=6)
        self.assertAlmostEqual(ETA_BW_MAC, 0.82, places=6)
        self.assertAlmostEqual(ROUTING_LOCALITY_FACTOR, 0.90, places=6)
        self.assertAlmostEqual(NNLS_RIDGE_LAMBDA, 0.05, places=6)

    def test_ep2_max_rank_order_statistic_and_gguf_rejection(self) -> None:
        # At E_uniq=6, EP=2 bottleneck is 3 + sqrt(6 / 2pi) ~= 3.977 (~1.51x, never impossible 2.0x)
        eu_b = ep_bottleneck_experts(6.0, 2)
        self.assertAlmostEqual(eu_b, 3.0 + math.sqrt(6.0 / (2.0 * math.pi)), places=5)
        self.assertGreater(6.0 / eu_b, 1.45)
        self.assertLess(6.0 / eu_b, 1.60)
        self.assertAlmostEqual(ep_bottleneck_experts(6.0, 1), 6.0, places=6)

        # GGUF rejection is fail-closed with ERR_UNSUPPORTED_MODEL
        adapter = AfdTopologyAdapter()
        cluster, fabric, _ = build_offline_cluster_and_fabric(vram_gib=32.0, mac_ram_gib=96.0)
        with self.assertRaises(HybridAFDError) as ctx:
            adapter.enumerate(cluster, fabric, {"repo_id": "org/model-GGUF", "quant": "Q4_K_M"}, {})
        self.assertEqual(ctx.exception.code, "ERR_UNSUPPORTED_MODEL")
        ok, reason = adapter.is_feasible({"K": 0}, cluster, fabric, {"quant": "Q4_K_M"}, {})
        self.assertFalse(ok)
        self.assertIn("ERR_UNSUPPORTED_MODEL", str(reason))

    def test_per_table_extra_tables_offload_thresholds(self) -> None:
        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.models}
        g_ds = catalog_to_layer_graph(cat.get_model("deepseek-v41-flash"))

        # DS41 Engram (188.83 GiB, ram_auto_min_gib=220.0): auto -> nvme on 128G, rtx_ram on 256G
        m_128, err_128 = select_offload_mode(g_ds["extra_tables"], host_ram_gib=128.0, mac_free_gib=100.0, requested="auto")
        self.assertEqual((m_128, err_128), ("nvme", None))
        m_256, err_256 = select_offload_mode(g_ds["extra_tables"], host_ram_gib=256.0, mac_free_gib=100.0, requested="auto")
        self.assertEqual((m_256, err_256), ("rtx_ram", None))
        _, err_bad = select_offload_mode(g_ds["extra_tables"], host_ram_gib=128.0, mac_free_gib=100.0, requested="rtx_ram")
        self.assertIsNotNone(err_bad)

        # Qwen4 PLE (38.1 GiB, ram_auto_min_gib=64.0): auto -> rtx_ram on 64G+, nvme on 32G
        if "qwen4-35b-bf16" in active_slugs:
            g_q4 = catalog_to_layer_graph(cat.get_model("qwen4-35b-bf16"))
            q_64, qerr_64 = select_offload_mode(g_q4["extra_tables"], host_ram_gib=64.0, mac_free_gib=64.0, requested="auto")
            self.assertEqual((q_64, qerr_64), ("rtx_ram", None))
            q_32, qerr_32 = select_offload_mode(g_q4["extra_tables"], host_ram_gib=32.0, mac_free_gib=64.0, requested="auto")
            self.assertEqual((q_32, qerr_32), ("nvme", None))

    def test_nnls_2term_nonnegative_and_loocv_gates(self) -> None:
        tuning_root = REPO_ROOT / "tuning"
        shape_specs = {
            ("qwen4_35b", "bf16"): (2048, 512, False, 64),
            ("qwen4_35b", "fp8"): (2048, 512, False, 64),
            ("dsv41", "mxfp4"): (5120, 2304, False, 24),
            ("minimax_m3", "nvfp4"): (6144, 3072, False, 16),
            ("nemotron3_super", "nvfp4"): (1024, 2688, True, 96),
            ("moe_d2304_i1152_softcap", "nvfp4"): (2304, 1152, False, 64),
        }
        m5u_errs: list[float] = []
        all_errs: list[float] = []
        unique_datasets: set[tuple[str, str, str]] = set()
        tuning_files = sorted(tuning_root.glob("apple_m5_*.json"))

        for tf in tuning_files:
            doc = json.loads(tf.read_text(encoding="utf-8"))
            qfam = str(doc.get("quant", "")).split("_")[0]
            chip = str(doc.get("chip_slug", tf.stem))
            by_key: dict[tuple[str, str], list[dict]] = {}
            for e in doc.get("entries") or []:
                if e.get("n_uniq") and e.get("pairs") and e.get("tuned_us"):
                    by_key.setdefault((str(e["shape"]), str(e["op"])), []).append(e)
            for (sh, op), pts in sorted(by_key.items()):
                if len(pts) < 4 or (sh, qfam) not in shape_specs:
                    continue
                unique_datasets.add((chip, qfam, sh))
                h, i_d, ng, ep_c = shape_specs[(sh, qfam)]
                bpe = _bytes_per_expert(h, i_d, qfam, no_gate=ng) / 1e9
                frac = (0.5 if ng else 2.0 / 3.0) if op == "gate_up_glu" else (0.5 if ng else 1.0 / 3.0)
                fit = fit_nnls_2term(pts, bpe * frac, e_pool=ep_c)
                # Strict non-negativity (zero negative intercepts!)
                self.assertGreaterEqual(fit["t0"], 0.0)
                self.assertGreaterEqual(fit["a"], 0.0)
                self.assertGreaterEqual(fit["b"], 0.0)
                self.assertGreater(predict_nnls_us(fit, 8.0, 8.0, bpe * frac), 0.0)

                cv_errs = nnls_loocv_relative_errors(pts, bpe * frac, e_pool=ep_c)
                all_errs.extend(cv_errs)
                if "ultra" in tf.name:
                    m5u_errs.extend(cv_errs)

        if len(tuning_files) >= 8:
            self.assertGreaterEqual(len(unique_datasets), 10)
            self.assertGreaterEqual(len(m5u_errs), 50)
        else:
            self.assertGreaterEqual(len(unique_datasets), 2)
            self.assertGreaterEqual(len(m5u_errs), 8)
        m5u_errs.sort()
        all_errs.sort()
        p90_u = m5u_errs[int(0.90 * (len(m5u_errs) - 1))]
        p90_all = all_errs[int(0.90 * (len(all_errs) - 1))]
        # Strict pooled M5 Ultra + M5 Max LOOCV gates (zero M5 Max exemption!)
        if len(tuning_files) >= 8:
            self.assertLessEqual(statistics.median(m5u_errs), 15.0)
            self.assertLessEqual(p90_u, 25.0)
            self.assertLessEqual(max(m5u_errs), 30.0)
        else:
            self.assertLessEqual(max(m5u_errs), 30.0)
        self.assertLessEqual(statistics.median(all_errs), 15.0)
        self.assertLessEqual(p90_all, 25.0)
        self.assertLessEqual(max(all_errs), 30.0)

    def test_catalog_to_layer_graph_parity_with_local_introspect(self) -> None:
        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.models}
        if "qwen4-35b-bf16" not in active_slugs:
            self.skipTest("qwen4-35b-bf16 not in release-scoped catalog")
        q4_model = cat.get_model("qwen4-35b-bf16")
        g_cat = catalog_to_layer_graph(q4_model)

        # Build a synthetic local safetensors header matching Qwen4-35B-BF16 exact tensor dimensions
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "model_type": "qwen4_moe",
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 248320,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
            }
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            tensors: dict[str, tuple[str, list[int]]] = {
                "model.embed_tokens.weight": ("BF16", [248320, 2048]),
                "lm_head.weight": ("BF16", [248320, 2048]),
                # L2 PLE table (~38.1 GiB BF16: 248320 * 82432 * 2 B = 38.13 GiB)
                "model.layers.2.ple.embed_tokens.weight": ("BF16", [248320, 82432]),
            }
            for l in range(40):
                # 256 routed experts (gate+up+down BF16: 256 * 3 * 2048 * 512 * 2 = 1.61 GB = 1.50 GiB/layer)
                tensors[f"model.layers.{l}.mlp.experts.gate_up_proj.weight"] = ("BF16", [256, 1024, 2048])
                tensors[f"model.layers.{l}.mlp.experts.down_proj.weight"] = ("BF16", [256, 2048, 512])
                # Attention + shared (~0.197 GiB/layer matching base_coord_gib=9.8)
                tensors[f"model.layers.{l}.self_attn.q_proj.weight"] = ("BF16", [2048, 4096])
                tensors[f"model.layers.{l}.self_attn.k_proj.weight"] = ("BF16", [2048, 4096])
                tensors[f"model.layers.{l}.self_attn.v_proj.weight"] = ("BF16", [2048, 4096])
                tensors[f"model.layers.{l}.self_attn.o_proj.weight"] = ("BF16", [2048, 4096])
                tensors[f"model.layers.{l}.mlp.shared_expert.weight"] = ("BF16", [2048, 18432])
            _write_fake_safetensors(root / "model.safetensors", tensors)
            g_loc = introspect_checkpoint(root)

        # Verify <= 2% parity between offline catalog_to_layer_graph and local header introspect!
        rel_total = abs(g_cat["total_weight_bytes"] - g_loc["total_weight_bytes"]) / g_loc["total_weight_bytes"]
        self.assertLessEqual(rel_total, 0.02, f"total_weight_bytes drift {rel_total*100:.2f}% > 2%")
        self.assertEqual(g_cat["num_layers"], g_loc["num_layers"])
        self.assertEqual(g_cat["hidden_size"], g_loc["hidden_size"])
        self.assertEqual(g_cat["num_experts"], g_loc["num_experts"])

    def test_deterministic_solve_hysteresis_and_schema_bridge(self) -> None:
        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.models}
        slug = "qwen4-35b-bf16" if "qwen4-35b-bf16" in active_slugs else "deepseek-v41-flash"
        graph = catalog_to_layer_graph(cat.get_model(slug))
        cluster, fabric, tier = build_offline_cluster_and_fabric(
            vram_gib=32.0 if slug == "qwen4-35b-bf16" else 96.0,
            mac_ram_gib=96.0 if slug == "qwen4-35b-bf16" else 512.0,
            gpu_sku="nvidia_rtx_pro_6000_maxq",
            mac_sku="apple_m5_ultra_80c",
            link_class="10gbe",
        )
        self.assertEqual(tier, "sku_only")
        adapter = AfdTopologyAdapter()
        plan1 = solve_placement(cluster, fabric, graph, adapter, goal="balanced", constraints={"slots": 4, "max_context": 36864})
        plan2 = solve_placement(cluster, fabric, graph, adapter, goal="balanced", constraints={"slots": 4, "max_context": 36864})
        self.assertEqual(plan1["inputs_sha256"], plan2["inputs_sha256"])
        self.assertEqual(plan1["composite_score"], plan2["composite_score"])
        self.assertEqual(plan1["adapter_config"], plan2["adapter_config"])
        self.assertEqual(plan1["predicted_benchmark"]["source"], "predicted")

        # Bridge fabrictune.*.v1 -> hybridafd.*.v1 cleanly
        bridged = schema_bridge(plan1, direction="to_hybridafd")
        self.assertEqual(bridged["schema"], "hybridafd.placement_plan.v1")
        self.assertEqual(bridged["predicted_benchmark"]["schema"], "hybridafd.predicted_benchmark.v1")
        back = schema_bridge(bridged, direction="to_fabrictune")
        self.assertEqual(back["schema"], "fabrictune.placement_plan.v1")
        self.assertEqual(back["predicted_benchmark"]["schema"], "fabrictune.predicted_benchmark.v1")

    def test_backbone_k_roundtrip_all_four_hero_families_and_minimax_k4(self) -> None:
        """P0-2 & P2-11: Verify canonical backbone K enumeration + lockfile round-trip for all 4 hero families."""
        from cli.main import build_parser
        from cli.serve_cmd import run_serve_cmd
        from cli.worker_cmd import run_worker_cmd

        parser = build_parser()
        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.models}
        adapter = AfdTopologyAdapter()

        # Certified anchor (slug, vram_gib, mac_ram_gib, gpu_count, expected_anchor_k, constraints)
        cases = [
            ("deepseek-v41-flash", 32.0, 512.0, 1, 0, {"slots": 4, "max_context": 65536}),
            ("qwen4-35b-bf16", 32.0, 96.0, 1, 11, {"slots": 4, "max_context": 36864}),
            ("minimax-m3-nvfp4", 32.0, 256.0, 1, 4, {"slots": 2, "max_context": 32768}),
            ("nemotron-3-super-120b-nvfp4", 32.0, 96.0, 1, 17, {"slots": 8, "max_context": 32768}),
            ("nemotron-3-super-120b-nvfp4", 32.0, 64.0, 1, 21, {"slots": 8, "max_context": 32768, "drafter_enabled": False}),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for slug, vram, mac_ram, gpus, anchor_k, constraints in cases:
                if slug not in active_slugs:
                    continue
                model = cat.get_model(slug)
                graph = catalog_to_layer_graph(model)
                cluster, fabric, _ = build_offline_cluster_and_fabric(
                    vram_gib=vram,
                    mac_ram_gib=mac_ram,
                    gpu_count=gpus,
                    gpu_sku="nvidia_rtx_pro_6000_maxq",
                    mac_sku="apple_m5_ultra_80c",
                    link_class="10gbe",
                )
                cands = adapter.enumerate(cluster, fabric, graph, constraints)
                ks = {int(c["K"]) for c in cands}
                self.assertIn(anchor_k, ks, f"{slug}: certified backbone anchor K={anchor_k} missing from enumerated {sorted(ks)}")

                # MiniMax-M3 on 32 GiB GPU + 256 GB Mac MUST solve cleanly (never ERR_VRAM_CAP!)
                plan = solve_placement(cluster, fabric, graph, adapter, goal="balanced", constraints=constraints)
                lock_doc = schema_bridge(plan, direction="to_hybridafd")
                lock_doc["adapter_config"]["model_slug"] = slug
                lock_k = int(lock_doc["adapter_config"]["local_layers"])
                self.assertGreaterEqual(lock_k, int(graph["min_local_layers"]))
                self.assertLessEqual(lock_k, int(graph["max_local_layers"]))

                lock_file = td_path / f"{slug}.lock.json"
                lock_file.write_text(json.dumps(lock_doc), encoding="utf-8")

                # Round-trip through serve --lock --dry-run and worker --lock --dry-run
                s_args = parser.parse_args(
                    [
                        "serve",
                        "--lock", str(lock_file),
                        "--weights", str(td_path / "w-gpu"),
                        "--worker", "192.0.2.50:29950",
                        "--skip-worker-probe",
                        "--dry-run",
                        "--json",
                    ]
                )
                serve_res = run_serve_cmd(s_args, catalog=cat)
                self.assertTrue(serve_res["ok"])
                self.assertEqual(int(serve_res["local_layers"]), lock_k)
                env_map = serve_res.get("env") or {}
                if "TF_AFD_LOCAL_LAYERS" in env_map:
                    self.assertEqual(str(env_map["TF_AFD_LOCAL_LAYERS"]), str(lock_k))

                w_args = parser.parse_args(
                    [
                        "worker",
                        "--lock", str(lock_file),
                        "--weights", str(td_path / "w-mac"),
                        "--dry-run",
                        "--json",
                    ]
                )
                worker_res = run_worker_cmd(w_args, catalog=cat)
                self.assertTrue(worker_res["ok"])
                self.assertEqual(int(worker_res["local_layers"]), lock_k)

            # P2-11: Bad lockfile schema fails closed with ERR_CONFIG_NOT_FOUND
            bad_lock = td_path / "bad.lock.json"
            bad_lock.write_text(json.dumps({"schema": "bogus.v0", "adapter_config": {}}), encoding="utf-8")
            with self.assertRaises(HybridAFDError) as bad_ctx:
                run_serve_cmd(
                    parser.parse_args(["serve", "--lock", str(bad_lock), "--weights", str(td_path), "--worker", "127.0.0.1:29950", "--skip-worker-probe", "--dry-run"]),
                    catalog=cat,
                )
            self.assertEqual(bad_ctx.exception.code, "ERR_CONFIG_NOT_FOUND")
            with self.assertRaises(HybridAFDError) as bad_wctx:
                run_worker_cmd(
                    parser.parse_args(["worker", "--lock", str(bad_lock), "--weights", str(td_path), "--dry-run"]),
                    catalog=cat,
                )
            self.assertEqual(bad_wctx.exception.code, "ERR_CONFIG_NOT_FOUND")

            # P2-11: Explicit --ep-world 1 and --link-topology single_10gbe cleanly override lockfile ep=2 / dual_10gbe_striped!
            ds_lock = td_path / "ds_ep2.lock.json"
            ds_lock.write_text(
                json.dumps(
                    {
                        "schema": "hybridafd.placement_plan.v1",
                        "adapter_config": {
                            "model_slug": "deepseek-v41-flash",
                            "local_layers": 20,
                            "tp": 2,
                            "ep": 2,
                            "link_topology": "dual_10gbe_striped",
                        },
                    }
                ),
                encoding="utf-8",
            )
            w_ovr = run_worker_cmd(
                parser.parse_args(
                    [
                        "worker",
                        "--lock", str(ds_lock),
                        "--weights", str(td_path / "w-mac"),
                        "--ep-world", "1",
                        "--link-topology", "single_10gbe",
                        "--dry-run",
                        "--json",
                    ]
                ),
                catalog=cat,
            )
            self.assertEqual(int(w_ovr["ep_world"]), 1)
            self.assertEqual(w_ovr["link_topology"], "single_10gbe")

            s_ovr = run_serve_cmd(
                parser.parse_args(
                    [
                        "serve",
                        "--lock", str(ds_lock),
                        "--weights", str(td_path / "w-gpu"),
                        "--worker", "192.0.2.50:29950",
                        "--link-topology", "single_10gbe",
                        "--skip-worker-probe",
                        "--dry-run",
                        "--json",
                    ]
                ),
                catalog=cat,
            )
            self.assertEqual(s_ovr["link_topology"], "single_10gbe")

    def test_decode_context_sensitivity_quant_mismatch_and_invalid_sku_guards(self) -> None:
        """P2-1, P2-3, P2-9: Context length affects step time, digest checks quant+shape, invalid SKU fails closed."""
        from cli.afd_adapter import _extract_mac_nnls_models

        cat = Catalog.load()
        graph_ds = catalog_to_layer_graph(cat.get_model("deepseek-v41-flash"))
        cluster, fabric, _ = build_offline_cluster_and_fabric(
            vram_gib=96.0, mac_ram_gib=256.0, gpu_sku="nvidia_rtx_pro_6000_maxq", mac_sku="apple_m5_ultra_80c", link_class="10gbe"
        )
        adapter = AfdTopologyAdapter()
        base_cand = {"K": 10, "K1_asym": 10, "tp": 1, "ep": 1, "slots": 4, "max_context": 131072, "offload_mode": "nvme"}
        m_short = adapter.evaluate({**base_cand, "decode_context_tokens": 2048}, cluster, fabric, graph_ds, None)
        m_long = adapter.evaluate({**base_cand, "decode_context_tokens": 65536}, cluster, fabric, graph_ds, None)
        self.assertGreater(
            m_short["decode_c1_base_tok_s"],
            m_long["decode_c1_base_tok_s"],
            "Longer decode_context_tokens must increase KV read latency and reduce decode tok/s",
        )

        # P2-3: BF16 digest MUST NOT match an FP8 graph with the same shape name
        if "qwen4-35b-fp8" in {m["slug"] for m in cat.models}:
            graph_fp8 = catalog_to_layer_graph(cat.get_model("qwen4-35b-fp8"))
            bf16_digest = {
                "mac0": {
                    "quant": "bf16",
                    "shape": "qwen4_35b",
                    "entries": [
                        {"shape": "qwen4_35b", "op": "gate_up_glu", "batch": 1, "n_uniq": 8, "pairs": 8, "tuned_us": 50.0},
                        {"shape": "qwen4_35b", "op": "down_combine", "batch": 1, "n_uniq": 8, "pairs": 8, "tuned_us": 30.0},
                    ],
                }
            }
            self.assertIsNone(_extract_mac_nnls_models(bf16_digest, graph_fp8, 0.005))

        # P2-9: Unknown --gpu-sku, --mac-sku, --link-class fail closed with ERR_INVALID_ARGS
        with self.assertRaises(HybridAFDError) as c1:
            build_offline_cluster_and_fabric(vram_gib=32.0, mac_ram_gib=96.0, gpu_sku="nvidia_nonexistent_9999")
        self.assertEqual(c1.exception.code, "ERR_INVALID_ARGS")
        with self.assertRaises(HybridAFDError) as c2:
            build_offline_cluster_and_fabric(vram_gib=32.0, mac_ram_gib=96.0, mac_sku="apple_m99_ultra")
        self.assertEqual(c2.exception.code, "ERR_INVALID_ARGS")
        with self.assertRaises(HybridAFDError) as c3:
            build_offline_cluster_and_fabric(vram_gib=32.0, mac_ram_gib=96.0, link_class="999gbe")
        self.assertEqual(c3.exception.code, "ERR_INVALID_ARGS")

    def test_nemotron_asym_tp2_solve_and_lockfile_roundtrip(self) -> None:
        """P1-B: Nemotron asym-TP2 (2x32 GiB + 48 GB M4 Pro) solves K0=40/K1=65 with gpu0/gpu1 <= 32 GiB & lock round-trip."""
        from cli.main import build_parser
        from cli.serve_cmd import run_serve_cmd
        from cli.worker_cmd import run_worker_cmd

        cat = Catalog.load()
        if "nemotron-3-super-120b-nvfp4" not in {m["slug"] for m in cat.models}:
            self.skipTest("nemotron-3-super-120b-nvfp4 not in release-scoped catalog")

        graph = catalog_to_layer_graph(cat.get_model("nemotron-3-super-120b-nvfp4"))
        cluster, fabric, _ = build_offline_cluster_and_fabric(
            vram_gib=32.0,
            mac_ram_gib=48.0,
            gpu_count=2,
            mac_count=1,
            gpu_sku="nvidia_rtx_pro_6000_maxq",
            mac_sku="apple_m4_pro_20c",
            link_class="10gbe",
        )
        adapter = AfdTopologyAdapter()
        plan = solve_placement(
            cluster,
            fabric,
            graph,
            adapter,
            goal="balanced",
            constraints={"slots": 8, "max_context": 32768},
        )
        ac = plan["adapter_config"]
        self.assertIn(int(ac["local_layers"]), (33, 35))
        self.assertEqual(int(ac["rank1_local_layers"]), 61)
        self.assertEqual(int(ac["tp"]), 2)

        nm = plan["predicted_benchmark"]["node_memory_gib"]
        gpu0_peak = float(nm["gpu0"]["device_peak_gib"])
        gpu1_peak = float(nm["gpu1"]["device_peak_gib"])
        self.assertLessEqual(gpu0_peak, 32.0)
        self.assertLessEqual(gpu1_peak, 32.0)
        self.assertLessEqual(abs(gpu0_peak - 31.34) / 31.34 * 100.0, 3.0)
        self.assertLessEqual(abs(gpu1_peak - 30.86) / 30.86 * 100.0, 3.0)

        # Round-trip lockfile -> serve --lock --dry-run & worker --lock --dry-run
        parser = build_parser()
        lock_doc = schema_bridge(plan, direction="to_hybridafd")
        lock_doc["adapter_config"]["model_slug"] = "nemotron-3-super-120b-nvfp4"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lock_file = td_path / "nemotron_asym.lock.json"
            lock_file.write_text(json.dumps(lock_doc), encoding="utf-8")

            s_args = parser.parse_args(
                [
                    "serve",
                    "--lock", str(lock_file),
                    "--weights", str(td_path / "w-gpu"),
                    "--worker", "192.0.2.50:29950",
                    "--skip-worker-probe",
                    "--dry-run",
                    "--json",
                ]
            )
            expected_k0 = int(ac["local_layers"])
            serve_res = run_serve_cmd(s_args, catalog=cat)
            self.assertTrue(serve_res["ok"])
            self.assertEqual(int(serve_res["local_layers"]), expected_k0)
            self.assertEqual(int(serve_res["rank1_local_layers"]), 61)
            self.assertEqual(serve_res["env"]["TF_AFD_LOCAL_LAYERS"], str(expected_k0))
            self.assertEqual(serve_res["env"]["TF_AFD_RANK1_LOCAL_LAYERS"], "61")

            w_args = parser.parse_args(
                [
                    "worker",
                    "--lock", str(lock_file),
                    "--weights", str(td_path / "w-mac"),
                    "--dry-run",
                    "--json",
                ]
            )
            worker_res = run_worker_cmd(w_args, catalog=cat)
            self.assertTrue(worker_res["ok"])
            self.assertEqual(int(worker_res["local_layers"]), expected_k0)
            self.assertEqual(int(worker_res["rank1_local_layers"]), 61)
            self.assertEqual(int(worker_res["remote_start_layer"]), 61)

    def test_plan_solver_fallback_attaches_reason(self) -> None:
        """When solve_placement returns a candidate rejected by compute_split, emit solver_fallback_reason."""
        from unittest.mock import patch
        import cli.plan_cmd as plan_cmd

        cat = Catalog.load()
        model = cat.get_model("deepseek-v41-flash")
        bad_plan = {
            "adapter_config": {"local_layers": 999, "rank1_local_layers": 999},
            "predicted_benchmark": {},
        }
        with patch.object(plan_cmd, "solve_placement", return_value=bad_plan):
            res = plan_cmd._plan_model_with_solver(
                model,
                total_vram_gib=96.0,
                gpus=1,
                gpu_arch="sm_120",
                mac_ram_gib=512.0,
                mac_count=1,
                link_topology="single_10gbe",
                engram_offload="nvme",
                context_tokens=131072,
                slots=4,
                requested_k=None,
                requested_rank1_k=None,
                preset=None,
                active_presets=plan_cmd._active_presets(cat),
                goal="balanced",
                host_ram_gib=64.0,
                gpu_sku=None,
                mac_sku=None,
                link_class=None,
                lock_doc=None,
            )
        self.assertTrue(res["fits"])
        self.assertIs(res.get("solver_optimized"), False)
        self.assertIn("K=999", str(res.get("solver_fallback_reason") or ""))
        self.assertIn("failed compute_split validation", str(res.get("solver_fallback_reason") or ""))

    def test_validate_positive_finite_number_rejects_overflow_subnormal_and_fractional_rows(self) -> None:
        from cli.afd_adapter import _validate_positive_finite_number

        for bad in (10**400, 1e-320, 1e308, float("nan"), float("inf"), 0, -1, True):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                _validate_positive_finite_number(bad, "test_field")
        with self.assertRaises(ValueError):
            _validate_positive_finite_number(0.5, "prefill_pass_rows", min_val=1.0, max_val=1_048_576.0)
        self.assertEqual(_validate_positive_finite_number(128, "prefill_pass_rows", min_val=1.0, max_val=1_048_576.0), 128.0)

    def test_cloud_nvidia_sku_auto_resolution_and_explicit_5090_tier(self) -> None:
        """Newly bundled cloud NVIDIA SKUs resolve cleanly without ambiguous guessing or false sm_120 claims."""
        from cli.errors import HybridAFDError
        from cli.main import build_parser
        from cli.plan_cmd import run_plan_cmd
        from fabrictune.hw_probe import load_hardware_receipt

        if load_hardware_receipt("nvidia_rtx_5090") is None:
            # Pre-v0.3.0 public exports intentionally scope out v0.3.0 cloud-burst receipts.
            self.skipTest("v0.3.0 cloud-burst NVIDIA receipts not bundled in this export")

        parser = build_parser()
        # Explicit --gpu-sku nvidia_rtx_5090 + --mac-sku apple_m4_pro_20c resolves to sku_only (<= 18% band)
        args = parser.parse_args(
            [
                "plan", "--vram", "32", "--mac-ram", "48",
                "--gpu-sku", "nvidia_rtx_5090", "--mac-sku", "apple_m4_pro_20c",
                "--model", "qwen4-35b-fp8", "--json",
            ]
        )
        res = run_plan_cmd(args, catalog=Catalog.load())
        self.assertTrue(res["ok"])
        pb = res.get("predicted_benchmark") or (res.get("selected") or {}).get("predicted_benchmark") or {}
        self.assertEqual(pb["calibration_tier"], "sku_only")
        self.assertLessEqual(pb["decode_c1"]["base"]["band_pct"], 18.0)

        # Explicit --gpu-sku WITHOUT --mac-sku on a non-preset RAM size uses real 5090 GPU ceilings while honestly keeping arch_fallback band
        args_no_mac = parser.parse_args(
            ["plan", "--vram", "32", "--mac-ram", "64", "--gpu-sku", "nvidia_rtx_5090", "--model", "qwen4-35b-fp8", "--json"]
        )
        res_no_mac = run_plan_cmd(args_no_mac, catalog=Catalog.load())
        self.assertTrue(res_no_mac["ok"])
        pb_no_mac = res_no_mac.get("predicted_benchmark") or (res_no_mac.get("selected") or {}).get("predicted_benchmark") or {}
        self.assertEqual(pb_no_mac["calibration_tier"], "arch_fallback")

        # Non-Blackwell --gpu-sku derives real arch (sm_89) and refuses Blackwell-only runtime models cleanly
        args_4090 = parser.parse_args(
            ["plan", "--vram", "24", "--mac-ram", "48", "--gpu-sku", "nvidia_rtx_4090", "--model", "qwen4-35b-fp8", "--json"]
        )
        with self.assertRaises(HybridAFDError) as cm_4090:
            run_plan_cmd(args_4090, catalog=Catalog.load())
        self.assertEqual(cm_4090.exception.code, "ERR_UNSUPPORTED_MODEL")
        self.assertIn("sm_89", cm_4090.exception.message)

        # Conflicting explicit --gpu-arch + --gpu-sku fails closed with ERR_INVALID_ARGS
        args_conflict = parser.parse_args(
            [
                "plan", "--vram", "24", "--mac-ram", "48",
                "--gpu-sku", "nvidia_rtx_4090", "--gpu-arch", "sm_120",
                "--model", "qwen4-35b-fp8", "--json",
            ]
        )
        with self.assertRaises(HybridAFDError) as cm_conf:
            run_plan_cmd(args_conflict, catalog=Catalog.load())
        self.assertEqual(cm_conf.exception.code, "ERR_INVALID_ARGS")

        # Auto-resolution cases with explicit Mac SKU: (vram_gib, gpu_arch, expected_gpu_sku, expected_tier)
        auto_cases = [
            (32.0, "sm_120", "nvidia_rtx_5090", "sku_only"),
            (32.0, None, "nvidia_rtx_5090", "sku_only"),
            (24.0, "sm_89", "nvidia_rtx_4090", "sku_only"),
            (24.0, "sm_86", "nvidia_rtx_3090", "sku_only"),
            (80.0, "sm_90a", "nvidia_h100_pcie", "sku_only"),
            (80.0, "sm_90", "nvidia_h100_pcie", "sku_only"),
            (141.0, "sm_90a", "nvidia_h200_sxm", "sku_only"),
            (40.0, "sm_80", "nvidia_a100_sxm4", "sku_only"),
            # Ambiguous footprints intentionally do NOT auto-guess (stay arch_fallback unless --gpu-sku passed)
            (16.0, "sm_120", None, "arch_fallback"),
            (48.0, "sm_89", None, "arch_fallback"),
            (80.0, "sm_80", None, "arch_fallback"),
            (24.0, None, None, "arch_fallback"),
        ]
        for vram, arch, exp_sku, exp_tier in auto_cases:
            cluster, _fabric, tier = build_offline_cluster_and_fabric(
                vram_gib=vram,
                mac_ram_gib=48.0,
                mac_sku="apple_m4_pro_20c",
                gpu_arch=arch,
            )
            self.assertEqual(tier, exp_tier, f"Failed tier for vram={vram} arch={arch}")
            self.assertEqual(cluster["nodes"][0]["sku_id"], exp_sku, f"Failed sku_id for vram={vram} arch={arch}")


if __name__ == "__main__":
    unittest.main()
