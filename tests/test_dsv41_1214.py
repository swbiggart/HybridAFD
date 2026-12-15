# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for DeepSeek-V4.1-Flash-1214 integration (PR 1–4)."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from cli.catalog import Catalog
from cli.download_cmd import run_download_cmd, validate_local_weights
from cli.errors import HybridAFDError
from cli.main import build_parser
from cli.plan_cmd import compute_standalone_memory_budget
from cli.serve_cmd import resolve_mac_server_binary, run_serve_cmd
from slicer.prepare_dsv41_gpu import classify_dsv41_tensor, prepare_dsv41_gpu_checkpoint


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hbytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(body))


class TestDeepSeekV411214(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cat = Catalog.load()
        cls.model = cls.cat.get_model("deepseek-v41-flash")

    def test_catalog_1214_fields(self) -> None:
        self.assertEqual(self.model["upstream_repo"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(self.model["upstream_revision"], "1589ebaad349c28fa53ee02584ff0b48c1728522")
        self.assertTrue(self.model["standalone_supported"])
        self.assertTrue(self.model["has_vision"])
        self.assertEqual(self.model["max_local_layers"], 37)
        self.assertGreaterEqual(self.model["vision_vram_gib"], 1.3)
        caps = self.model["capabilities"]
        self.assertEqual(caps["standalone_mac_binary"], "hybridafd-dsv41-mac-server")
        self.assertTrue(caps["supports_ep2"])
        self.assertTrue(caps["has_vision"])
        self.assertEqual(len(caps["expected_chat_template_sha256"]), 64)

    def test_standalone_mac_memory_budget_subtracts_engram(self) -> None:
        # 512 GiB Mac Studio: 440 GiB wired cap, ~286.2 GiB active weights + 17 GiB Engram cache -> fits with NVMe Engram
        b512 = compute_standalone_memory_budget(
            self.model,
            standalone_kind="mac",
            total_mem_gib=512.0,
            eff_ctx=32768,
            eff_slots=4,
        )
        self.assertTrue(b512["fits"])
        self.assertEqual(b512["resolved_ple"], "nvme")
        self.assertAlmostEqual(b512["engram_cache_gib"], 17.0, places=1)
        self.assertLess(b512["used_gib"], 320.0)

        # 256 GiB Mac Studio: below 384 GiB standalone_mac_min_gib -> does not fit
        b256 = compute_standalone_memory_budget(
            self.model,
            standalone_kind="mac",
            total_mem_gib=256.0,
            eff_ctx=32768,
            eff_slots=4,
        )
        self.assertFalse(b256["fits"])

    def test_download_pins_upstream_revision(self) -> None:
        for role in ("standalone", "mac", "gpu"):
            args = SimpleNamespace(
                model="deepseek-v41-flash",
                role=role,
                dir="/tmp/dsv41-test-dl",
                weights=None,
                local_layers=0 if role != "standalone" else None,
                local_layer_mask=None,
                index=None,
                drafter_id=None,
                dry_run=True,
            )
            res = run_download_cmd(args, catalog=self.cat)
            self.assertTrue(res["ok"])
            self.assertIn("--revision", res["command"])
            self.assertIn("1589ebaad349c28fa53ee02584ff0b48c1728522", res["command"])
            self.assertEqual(res["plan"]["revision"], "1589ebaad349c28fa53ee02584ff0b48c1728522")

    def test_validate_local_weights_rejects_stale_1017_template(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text('{"model_type":"deepseek_v41"}', encoding="utf-8")
            (d / "chat_template.jinja").write_text("stale-1017-template\n", encoding="utf-8")
            _write_fake_safetensors(d / "model-00001-of-00048.safetensors", {"embed.weight": ("BF16", [2], b"\x00\x00\x00\x00")})
            with self.assertRaises(HybridAFDError) as ctx:
                validate_local_weights(d, self.model, "mac")
            self.assertEqual(ctx.exception.code, "ERR_WEIGHTS_MISMATCH")
            self.assertIn("chat_template.jinja", ctx.exception.message)

    def test_validate_local_weights_rejects_missing_template_and_wrong_revision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text('{"model_type":"deepseek_v41"}', encoding="utf-8")
            _write_fake_safetensors(d / "model-00001-of-00048.safetensors", {"embed.weight": ("BF16", [2], b"\x00\x00\x00\x00")})
            with self.assertRaises(HybridAFDError) as ctx:
                validate_local_weights(d, self.model, "mac")
            self.assertEqual(ctx.exception.code, "ERR_WEIGHTS_MISMATCH")
            self.assertIn("missing required chat_template.jinja", ctx.exception.message)

            (d / ".hybridafd_revision.json").write_text(
                json.dumps({"model": "deepseek-v41-flash", "upstream_revision": "0000000000000000000000000000000000001017"}),
                encoding="utf-8",
            )
            with self.assertRaises(HybridAFDError) as ctx2:
                validate_local_weights(d, self.model, "mac")
            self.assertEqual(ctx2.exception.code, "ERR_WEIGHTS_MISMATCH")
            self.assertIn("revision mismatch", ctx2.exception.message)

    def test_validate_standalone_allows_external_packed_engram(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "ckpt"
            ed = Path(td) / "engram"
            d.mkdir()
            ed.mkdir()
            (d / "config.json").write_text('{"model_type":"deepseek_v41"}', encoding="utf-8")
            (d / ".hybridafd_revision.json").write_text(
                json.dumps({"model": "deepseek-v41-flash", "upstream_revision": self.model["upstream_revision"]}),
                encoding="utf-8",
            )
            _write_fake_safetensors(d / "model-00001-of-00048.safetensors", {"embed.weight": ("BF16", [2], b"\x00\x00\x00\x00")})
            (d / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "embed.weight": "model-00001-of-00048.safetensors",
                        "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
                    }
                }),
                encoding="utf-8",
            )
            # Without packed engram manifest -> must fail closed
            with self.assertRaises(HybridAFDError) as ctx:
                validate_local_weights(d, self.model, "standalone")
            self.assertEqual(ctx.exception.code, "ERR_WEIGHTS_MISMATCH")

            # With external packed engram manifest -> missing engram-only shard is allowed
            (ed / "engram-manifest.json").write_text('{"version":1}\n', encoding="utf-8")
            res = validate_local_weights(d, self.model, "standalone", engram_dir=ed)
            self.assertTrue(res["ok"])

    def test_resolve_mac_server_binary_and_serve_standalone_vision(self) -> None:
        b = resolve_mac_server_binary(None, self.model)
        self.assertEqual(b.name, "hybridafd-dsv41-mac-server")

        parser = build_parser()
        args = parser.parse_args([
            "serve",
            "--model", "deepseek-v41-flash",
            "--weights", "/tmp/nonexistent-dsv41-1214",
            "--engram-dir", "/tmp/nonexistent-dsv41-engram",
            "--standalone",
            "--vision",
            "--dry-run",
        ])
        res = run_serve_cmd(
            args,
            catalog=self.cat,
            platform_fn=lambda: "Darwin",
            mac_probe_fn=lambda: {"ram_gib": 512.0, "wired_limit_mb": 0},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["execution_topology"], "standalone_mac")
        self.assertIn("--vision", res["command"])
        self.assertNotIn("--engram-dir", res["command"])
        self.assertEqual(res["env"]["TF_DSV41_ENGRAM_DIR"], "/tmp/nonexistent-dsv41-engram")

        # --vision on a non-vision model fails closed
        bad_args = parser.parse_args([
            "serve",
            "--model", "qwen4-35b-fp8",
            "--weights", "/tmp/nonexistent-qwen4",
            "--standalone",
            "--vision",
            "--dry-run",
        ])
        with self.assertRaises(HybridAFDError) as ctx:
            run_serve_cmd(
                bad_args,
                catalog=self.cat,
                platform_fn=lambda: "Darwin",
                mac_probe_fn=lambda: {"ram_gib": 128.0, "wired_limit_mb": 0},
            )
        self.assertEqual(ctx.exception.code, "ERR_UNSUPPORTED_MODEL")

    def test_slicer_1214_vision_bias_vl_license_and_fail_closed(self) -> None:
        self.assertEqual(classify_dsv41_tensor("vision.blocks.0.attn.qkv.weight", 0), "model-vision.safetensors")
        self.assertEqual(classify_dsv41_tensor("aligner.fc1.weight", 0), "model-vision.safetensors")
        self.assertEqual(classify_dsv41_tensor("layers.5.ffn.gate.bias_vl", 0), "model-upper-nonrouted.safetensors")
        self.assertIsNone(classify_dsv41_tensor("layers.5.ffn.experts.0.w1.weight", 0))
        self.assertEqual(classify_dsv41_tensor("layers.39.ffn.experts.0.w1.weight", 40), "model-layer-39.safetensors")
        with self.assertRaises(ValueError):
            classify_dsv41_tensor("unknown_future_module.weight", 0)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "config.json").write_text("{}", encoding="utf-8")
            (src / "LICENSE").write_text("MIT License\n", encoding="utf-8")
            _write_fake_safetensors(
                src / "model-00001-of-00001.safetensors",
                {
                    "embed.weight": ("BF16", [2], b"\x00\x00\x00\x00"),
                    "vision.blocks.0.norm1.weight": ("BF16", [2], b"\x00\x00\x00\x00"),
                    "aligner.proj.weight": ("BF16", [2], b"\x00\x00\x00\x00"),
                    "layers.0.ffn.gate.bias_vl": ("F32", [1], b"\x00\x00\x00\x00"),
                    "layers.0.ffn.experts.0.w1.weight": ("U8", [4], b"\x01\x02\x03\x04"),
                },
            )
            (src / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "embed.weight": "model-00001-of-00001.safetensors",
                        "vision.blocks.0.norm1.weight": "model-00001-of-00001.safetensors",
                        "aligner.proj.weight": "model-00001-of-00001.safetensors",
                        "layers.0.ffn.gate.bias_vl": "model-00001-of-00001.safetensors",
                        "layers.0.ffn.experts.0.w1.weight": "model-00001-of-00001.safetensors",
                    }
                }),
                encoding="utf-8",
            )
            prepare_dsv41_gpu_checkpoint(src, dst, local_layers=0, pack_engram=False, include_vision=True)
            vis_sf = dst / "model-vision.safetensors"
            upper_sf = dst / "model-upper-nonrouted.safetensors"
            self.assertTrue(vis_sf.is_file())
            self.assertTrue(upper_sf.is_file())
            self.assertTrue((dst / "LICENSE").is_file())
            from slicer.prepare_dsv41_gpu import _read_safetensors_header
            vis_hdr, _ = _read_safetensors_header(vis_sf)
            upper_hdr, _ = _read_safetensors_header(upper_sf)
            self.assertIn("vision.blocks.0.norm1.weight", vis_hdr)
            self.assertIn("aligner.proj.weight", vis_hdr)
            self.assertIn("layers.0.ffn.gate.bias_vl", upper_hdr)
            self.assertNotIn("layers.0.ffn.experts.0.w1.weight", upper_hdr)

    def test_split_per_gpu_vram_cap_k10_vision_and_tp2(self) -> None:
        from cli.errors import HybridAFDError
        from cli.serve_cmd import run_serve_cmd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gdir = root / "dsv41-k10"
            gdir.mkdir()
            (gdir / "config.json").write_text('{"model_type":"deepseek_v41"}', encoding="utf-8")
            (gdir / ".hybridafd_revision.json").write_text(
                json.dumps({"model": "deepseek-v41-flash", "upstream_revision": self.model["upstream_revision"]}),
                encoding="utf-8",
            )
            for fn in (
                "model-top.safetensors",
                "model-upper-nonrouted.safetensors",
                "model-vision.safetensors",
                "engram-token-map.bin",
                "engram-l1-r0of1.bin",
                "engram-l14-r0of1.bin",
            ):
                (gdir / fn).write_bytes(b"\x00" * 32)
            for idx in range(25):
                (gdir / f"model-layer-{idx:02d}.safetensors").write_bytes(b"\x00" * 32)
            fake_bin = root / "hybridafd-dsv41-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            def _ns(gpus: int, local_layers: int) -> SimpleNamespace:
                return SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(gdir),
                    local_layers=local_layers,
                    rank1_local_layers=None,
                    gpus=gpus,
                    worker="198.51.100.10:29950",
                    worker_peer1=None,
                    link_topology="single_10gbe",
                    nic0_iface=None,
                    nic0_src_ip=None,
                    nic1_iface=None,
                    nic1_src_ip=None,
                    token="secret-tok",
                    bind="127.0.0.1",
                    port=28130,
                    stats_port=28131,
                    api_key=None,
                    unsafe_no_auth=False,
                    standalone=False,
                    vision=True,
                    engram_offload="rtx_ram",
                    engram_dir=None,
                    ple_offload="auto",
                    drafter=None,
                    no_drafts=False,
                    dspark_block=None,
                    dspark_policy=None,
                    dspark_min_k=None,
                    context=65536,
                    parallel=16,
                    binary=str(fake_bin),
                    skip_worker_probe=True,
                    strict=False,
                    dry_run=True,
                    json=True,
                )

            # 1x RTX PRO 6000 (95.6 GiB): K=10 + --vision (89.9 GiB <= 91.6 GiB cap) passes
            res1 = run_serve_cmd(
                _ns(gpus=1, local_layers=10),
                gpu_probe_fn=lambda: {
                    "driver_ok": True,
                    "gpus": 1,
                    "total_vram_gib": 95.6,
                    "arch": "sm_120",
                    "names": ["RTX PRO 6000"],
                    "link_gbps": 100.0,
                },
            )
            self.assertTrue(res1["ok"])

            # 2x RTX PRO 6000 (191.2 GiB total, 95.6 GiB/GPU): per-GPU cap is 2 * 91.6 = 183.2 GiB
            # K=24 + --vision = 16.45 + 3.45 + 24*6.87 + 1.3 = 186.1 GiB -> MUST reject ERR_VRAM_CAP
            # (would have silently slipped past a flat 191.2 - 4.0 = 187.2 GiB total cap!)
            with self.assertRaises(HybridAFDError) as cm:
                run_serve_cmd(
                    _ns(gpus=2, local_layers=24),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 191.2,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000", "RTX PRO 6000"],
                        "link_gbps": 100.0,
                    },
                )
            self.assertEqual(cm.exception.code, "ERR_VRAM_CAP")
            self.assertAlmostEqual(cm.exception.details["vram_cap_gib"], 183.2, places=1)

    def test_afd_adapter_vision_vram_accounting_gpu0_only(self) -> None:
        from cli.afd_adapter import AfdTopologyAdapter, catalog_to_layer_graph

        graph = catalog_to_layer_graph(self.model)
        self.assertAlmostEqual(float(graph["vision_vram_gib"]), 1.3, places=2)
        adapter = AfdTopologyAdapter()
        cluster = {
            "nodes": [
                {"id": "gpu0", "role": "coordinator", "host": {"vram_or_ram_gib": 95.59, "host_ram_usable_gib": 180.0}},
                {"id": "gpu1", "role": "coordinator", "host": {"vram_or_ram_gib": 95.59, "host_ram_usable_gib": 180.0}},
                {"id": "mac0", "role": "worker", "host": {"vram_or_ram_gib": 512.0}},
            ]
        }
        cand_base = {"K": 20, "K1_asym": 20, "tp": 2, "ep": 1, "slots": 16, "max_context": 131072, "offload_mode": "nvme", "drafter_enabled": True}
        mem_text = adapter._compute_memory_footprint(cand_base, cluster, graph)
        mem_vis = adapter._compute_memory_footprint({**cand_base, "vision_enabled": True}, cluster, graph)
        self.assertAlmostEqual(mem_vis["gpu_peak_per_rank"][0] - mem_text["gpu_peak_per_rank"][0], 1.3, places=3)
        self.assertAlmostEqual(mem_vis["gpu_peak_per_rank"][1] - mem_text["gpu_peak_per_rank"][1], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
