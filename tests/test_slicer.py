#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HybridAFD index-driven role-sliced checkpoint planner."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "slicer"))
import prepare_dsv41_gpu  # noqa: E402
import slice as slicer  # noqa: E402


def _synthetic_ds41_index() -> dict:
    """Synthetic 40-layer DS4.1-like safetensors index."""
    wmap = {
        "model.embed_tokens.weight": "model-00001-of-00045.safetensors",
        "lm_head.weight": "model-00044-of-00045.safetensors",
        "model.mtp.0.weight": "model-00045-of-00045.safetensors",
        "model.layers.1.engram.table": "model-00002-of-00045.safetensors",
        "model.layers.14.engram.table": "model-00015-of-00045.safetensors",
    }
    for layer in range(40):
        attn_shard = f"model-{layer + 3:05d}-of-00045.safetensors"
        wmap[f"model.layers.{layer}.self_attn.wq_a.weight"] = attn_shard
        wmap[f"model.layers.{layer}.mlp.shared_experts.w1.weight"] = attn_shard
        wmap[f"model.layers.{layer}.mlp.gate.weight"] = attn_shard
        exp_shard = (
            f"model-{layer + 3:05d}-of-00045.safetensors"
            if layer < 20
            else f"model-exp-{layer:02d}-of-40.safetensors"
        )
        wmap[f"model.layers.{layer}.mlp.experts.0.gate_proj.weight"] = exp_shard
        wmap[f"model.layers.{layer}.mlp.experts.383.down_proj.weight"] = exp_shard
    return {
        "metadata": {"total_size": int(475.2 * (1024 ** 3))},
        "weight_map": wmap,
    }


class TestSlicer(unittest.TestCase):
    def test_mac_moe_k20_only_selects_upper_routed_experts(self) -> None:
        idx = _synthetic_ds41_index()
        plan = slicer.plan_role_shards(idx, role="mac-moe", local_layers=20)
        self.assertEqual(plan["selected_shard_count"], 20)
        self.assertTrue(all(s.startswith("model-exp-") for s in plan["shards"]))
        self.assertEqual(plan["remote_expert_tensors"], 40)
        self.assertEqual(plan["shared_overlap_shards"], [])
        self.assertGreater(plan["est_saved_gib"], 250.0)

    def test_mac_moe_k22_shrinks_by_two_layers(self) -> None:
        idx = _synthetic_ds41_index()
        p20 = slicer.plan_role_shards(idx, role="mac-moe", local_layers=20)
        p22 = slicer.plan_role_shards(idx, role="mac-moe", local_layers=22)
        self.assertEqual(p22["selected_shard_count"], p20["selected_shard_count"] - 2)
        self.assertNotIn("model-exp-20-of-40.safetensors", p22["shards"])
        self.assertNotIn("model-exp-21-of-40.safetensors", p22["shards"])
        self.assertIn("model-exp-22-of-40.safetensors", p22["shards"])

    def test_rtx_coordinator_keeps_all_non_expert_and_prefix_shards(self) -> None:
        idx = _synthetic_ds41_index()
        plan = slicer.plan_role_shards(idx, role="rtx-coordinator", local_layers=20)
        self.assertIn("model-00001-of-00045.safetensors", plan["shards"])
        self.assertIn("model-00044-of-00045.safetensors", plan["shards"])
        self.assertIn("model-00045-of-00045.safetensors", plan["shards"])
        self.assertNotIn("model-exp-20-of-40.safetensors", plan["shards"])

    def test_build_download_command_hf_and_rsync(self) -> None:
        idx = _synthetic_ds41_index()
        plan = slicer.plan_role_shards(idx, role="mac-moe", local_layers=22)
        hf_cmd = slicer.build_download_command("deepseek-ai/DeepSeek-V4.1-Flash-1017", plan, "./models/mac")
        self.assertIn("download", hf_cmd)
        self.assertIn("model-exp-22-of-40.safetensors", hf_cmd)
        rs_cmd = slicer.build_download_command(
            "deepseek-ai/DeepSeek-V4.1-Flash-1017", plan, "./models/mac", peer_source="user@rtx:/srv/models/dsv41"
        )
        self.assertEqual(rs_cmd[0], "rsync")
        self.assertIn("--exclude", rs_cmd)

    def test_ffn_experts_naming_variant(self) -> None:
        idx = {
            "metadata": {"total_size": int(310.0 * (1024 ** 3))},
            "weight_map": {
                "layers.0.ffn.experts.0.w1.trellis": "shard-01.safetensors",
                "layers.20.ffn.experts.0.w1.trellis": "shard-21.safetensors",
                "layers.20.self_attn.wq.weight": "shard-20.safetensors",
            },
        }
        plan = slicer.plan_role_shards(idx, role="mac-moe", local_layers=20)
        self.assertEqual(plan["shards"], ["shard-21.safetensors"])
        self.assertEqual(plan["remote_expert_tensors"], 1)

    def test_prepare_dsv41_gpu_slices_synthetic_safetensors_byte_exact(self) -> None:
        """B1: verify prepare_dsv41_gpu.py partitions HF shards into engine layout byte-for-byte."""

        def write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
            hdr: dict[str, dict] = {}
            payload = bytearray()
            for name, (dtype, shape, raw) in tensors.items():
                start = len(payload)
                payload.extend(raw)
                hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
            hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            pad = (8 - (len(hb) % 8)) % 8
            hb += b" " * pad
            path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))

        def read_st(path: Path) -> dict[str, bytes]:
            hdr, base = prepare_dsv41_gpu._read_safetensors_header(path)
            raw = path.read_bytes()
            out: dict[str, bytes] = {}
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                s, e = meta["data_offsets"]
                out[name] = raw[base + s : base + e]
            return out

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "hf_raw"
            dst = Path(td) / "gpu_prepared"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"num_hidden_layers": 4}), encoding="utf-8")
            (src / "tokenizer.json").write_text("{}", encoding="utf-8")

            s1_tensors = {
                "embed.weight": ("BF16", [2, 2], b"\x01\x02\x03\x04\x05\x06\x07\x08"),
                "norm.weight": ("BF16", [2], b"\x11\x12\x13\x14"),
                "head.weight": ("BF16", [2, 2], b"\x21\x22\x23\x24\x25\x26\x27\x28"),
                "layers.0.attn.wq.weight": ("BF16", [2], b"\xaa\xbb\xcc\xdd"),
                "layers.0.ffn.experts.0.w1.weight": ("U8", [4], b"\x10\x20\x30\x40"),
                "layers.1.attn.wq.weight": ("BF16", [2], b"\x0a\x0b\x0c\x0d"),
                "layers.1.engram.embed.table": ("U8", [8], b"\xee" * 8),
            }
            s2_tensors = {
                "layers.2.attn.wq.weight": ("BF16", [2], b"\x31\x32\x33\x34"),
                "layers.2.ffn.shared.w1.weight": ("BF16", [2], b"\x41\x42\x43\x44"),
                "layers.2.ffn.experts.0.w1.weight": ("U8", [4], b"\x99\x88\x77\x66"),
                "layers.3.attn.wq.weight": ("BF16", [2], b"\x51\x52\x53\x54"),
                "layers.3.ffn.experts.383.w2.weight": ("U8", [4], b"\x55\x44\x33\x22"),
                "mtp.0.head.weight": ("BF16", [2], b"\x71\x72\x73\x74"),
            }
            write_st(src / "model-00001-of-00002.safetensors", s1_tensors)
            write_st(src / "model-00002-of-00002.safetensors", s2_tensors)
            wmap = {k: "model-00001-of-00002.safetensors" for k in s1_tensors}
            wmap.update({k: "model-00002-of-00002.safetensors" for k in s2_tensors})
            (src / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 128}, "weight_map": wmap}),
                encoding="utf-8",
            )

            summary = prepare_dsv41_gpu.prepare_dsv41_gpu_checkpoint(
                src, dst, local_layers=2, include_mtp=True, pack_engram=False
            )
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["local_layers"], 2)
            self.assertTrue((dst / "config.json").is_file())
            self.assertTrue((dst / "tokenizer.json").is_file())

            top = read_st(dst / "model-top.safetensors")
            self.assertEqual(set(top.keys()), {"embed.weight", "norm.weight", "head.weight"})
            self.assertEqual(top["embed.weight"], s1_tensors["embed.weight"][2])

            l0 = read_st(dst / "model-layer-00.safetensors")
            self.assertEqual(set(l0.keys()), {"layers.0.attn.wq.weight", "layers.0.ffn.experts.0.w1.weight"})
            self.assertEqual(l0["layers.0.ffn.experts.0.w1.weight"], s1_tensors["layers.0.ffn.experts.0.w1.weight"][2])

            # Engram table excluded from layer-01
            l1 = read_st(dst / "model-layer-01.safetensors")
            self.assertEqual(set(l1.keys()), {"layers.1.attn.wq.weight"})

            # Upper non-routed keeps attn & shared, strips ALL routed experts
            upper = read_st(dst / "model-upper-nonrouted.safetensors")
            self.assertEqual(
                set(upper.keys()),
                {"layers.2.attn.wq.weight", "layers.2.ffn.shared.w1.weight", "layers.3.attn.wq.weight"},
            )
            self.assertEqual(upper["layers.2.ffn.shared.w1.weight"], s2_tensors["layers.2.ffn.shared.w1.weight"][2])

            mtp0 = read_st(dst / "model-mtp-0.safetensors")
            self.assertEqual(mtp0["mtp.0.head.weight"], s2_tensors["mtp.0.head.weight"][2])
            self.assertEqual(summary["skipped_tensors"], 3)  # engram + 2 upper routed experts

    def test_prepare_dsv41_gpu_k0_and_low_k_arbitrary_splits(self) -> None:
        """Item 3: verify prepare_dsv41_gpu.py and slice.py handle K=0 (1x RTX 5090 + 512GB Mac) & low K cleanly."""
        idx = _synthetic_ds41_index()
        p0 = slicer.plan_role_shards(idx, role="mac-moe", local_layers=0)
        self.assertEqual(p0["remote_expert_tensors"], 80)  # all 40 layers * 2 expert tensors
        p10 = slicer.plan_role_shards(idx, role="mac-moe", local_layers=10)
        self.assertEqual(p10["remote_expert_tensors"], 60)  # layers 10..39 * 2 expert tensors

        def write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
            hdr: dict[str, dict] = {}
            payload = bytearray()
            for name, (dtype, shape, raw) in tensors.items():
                start = len(payload)
                payload.extend(raw)
                hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
            hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            hb += b" " * ((8 - (len(hb) % 8)) % 8)
            path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))

        def read_st(path: Path) -> dict[str, bytes]:
            hdr, base = prepare_dsv41_gpu._read_safetensors_header(path)
            raw = path.read_bytes()
            return {
                name: raw[base + meta["data_offsets"][0] : base + meta["data_offsets"][1]]
                for name, meta in hdr.items()
                if name != "__metadata__"
            }

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "hf_raw"
            dst_k0 = Path(td) / "gpu_k0"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"num_hidden_layers": 2}), encoding="utf-8")
            (src / "tokenizer.json").write_text("{}", encoding="utf-8")
            tensors = {
                "embed.weight": ("BF16", [2, 2], b"\x01" * 8),
                "norm.weight": ("BF16", [2], b"\x02" * 4),
                "head.weight": ("BF16", [2, 2], b"\x03" * 8),
                "layers.0.attn.wq_a.weight": ("BF16", [2], b"\xaa\xbb\xcc\xdd"),
                "layers.0.ffn.experts.0.w1.weight": ("U8", [4], b"\x10\x20\x30\x40"),
                "layers.1.attn.wq_a.weight": ("BF16", [2], b"\xee\xff\x11\x22"),
                "layers.1.engram.wkv.weight": ("BF16", [2], b"\x12\x34\x56\x78"),
                "layers.1.engram.embed.table": ("U8", [8], b"\x99" * 8),
                "layers.1.ffn.experts.0.w1.weight": ("U8", [4], b"\x55\x66\x77\x88"),
            }
            write_st(src / "model-00001-of-00001.safetensors", tensors)
            (src / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 128}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
                encoding="utf-8",
            )
            summary = prepare_dsv41_gpu.prepare_dsv41_gpu_checkpoint(
                src, dst_k0, local_layers=0, include_mtp=False, pack_engram=False
            )
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["local_layers"], 0)
            self.assertFalse((dst_k0 / "model-layer-00.safetensors").exists())
            upper = read_st(dst_k0 / "model-upper-nonrouted.safetensors")
            self.assertEqual(
                set(upper.keys()),
                {"layers.0.attn.wq_a.weight", "layers.1.attn.wq_a.weight", "layers.1.engram.wkv.weight"},
            )
            self.assertEqual(summary["skipped_tensors"], 3)  # 2 routed experts + 1 engram embed table


if __name__ == "__main__":
    unittest.main()
