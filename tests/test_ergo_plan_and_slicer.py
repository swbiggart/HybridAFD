# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Amazon Ergo 1.1T MXFP4 slicer, catalog entry, and offline planner."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli.catalog import Catalog, model_layer_stats, model_moe_layer_indices  # noqa: E402
from cli.plan_cmd import compute_split, run_plan_cmd  # noqa: E402
from cli.planner import evaluate_model  # noqa: E402
from slicer import prepare_ergo  # noqa: E402


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    ordered = sorted(tensors.items())
    for name, (dtype, shape, raw) in ordered:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _name, (_dtype, _shape, raw) in ordered:
            f.write(raw)


def _read_tensor_bytes(path: Path, name: str) -> tuple[dict[str, object], bytes]:
    hdr, base = prepare_ergo.read_safetensors_header(path)
    meta = hdr[name]
    s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    with path.open("rb") as f:
        f.seek(base + s)
        data = f.read(e - s)
    return meta, data


def _make_synthetic_ergo_repo(root: Path, *, num_experts: int = 8, hidden: int = 64, inter: int = 32) -> tuple[Path, dict[str, bytes]]:
    """Create a tiny 4-layer (L0 dense + L1..L3 MoE) synthetic Ergo repo across 3 safetensors shards."""
    cfg = {
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "num_hidden_layers": 4,
        "hidden_size": hidden,
        "intermediate_size": inter * 2,
        "moe_intermediate_size": inter,
        "shared_intermediate_size": hidden,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": 128,
        "first_k_dense_replace": 1,
        "local_attention_window": 512,
        "global_attention_every_n_layers": 4,
        "moe_expert_output_rms_norm": True,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")

    # Shard 1: top tensors (embed, norm, output)
    top_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "tok_embeddings.weight": ("BF16", [128, hidden], bytes((i % 251) for i in range(128 * hidden * 2))),
        "norm.weight": ("F32", [hidden], struct.pack(f"<{hidden}f", *[1.0] * hidden)),
        "output.weight": ("BF16", [128, hidden], bytes(((i * 3) % 251) for i in range(128 * hidden * 2))),
    }
    _write_safetensors(root / "model-00001-of-00003.safetensors", top_tensors)

    # Shard 2: L0 dense layer
    l0_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "layers.0.attention.wqkv.weight": ("BF16", [hidden, hidden], b"\x11\x22" * (hidden * hidden)),
        "layers.0.attention.wo.weight": ("BF16", [hidden, hidden], b"\x33\x44" * (hidden * hidden)),
        "layers.0.attention_norm.weight": ("F32", [hidden], struct.pack(f"<{hidden}f", *[1.0] * hidden)),
        "layers.0.feed_forward.up_proj.weight": ("BF16", [inter * 2, hidden], b"\x55\x66" * (inter * 2 * hidden)),
        "layers.0.feed_forward.down_proj.weight": ("BF16", [hidden, inter * 2], b"\x77\x88" * (hidden * inter * 2)),
    }
    _write_safetensors(root / "model-00002-of-00003.safetensors", l0_tensors)

    # Shard 3: L1..L3 stacked MoE layers (non-routed + 5 routed stacked tensors each)
    moe_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    expected_routed: dict[str, bytes] = {}
    for li in (1, 2, 3):
        moe_tensors[f"layers.{li}.attention.wqkv.weight"] = ("BF16", [hidden, hidden], bytes([li, 0xAA]) * (hidden * hidden))
        moe_tensors[f"layers.{li}.attention.wo.weight"] = ("BF16", [hidden, hidden], bytes([li, 0xBB]) * (hidden * hidden))
        moe_tensors[f"layers.{li}.feed_forward.gate_kernel"] = ("F32", [num_experts, hidden], struct.pack(f"<{num_experts * hidden}f", *[0.01 * li] * (num_experts * hidden)))
        moe_tensors[f"layers.{li}.feed_forward.router_bias"] = ("F32", [num_experts], struct.pack(f"<{num_experts}f", *[0.1 * e for e in range(num_experts)]))
        moe_tensors[f"layers.{li}.feed_forward.shared_up_proj"] = ("BF16", [hidden, hidden], bytes([li, 0xCC]) * (hidden * hidden))
        moe_tensors[f"layers.{li}.feed_forward.shared_down_proj"] = ("BF16", [hidden, hidden], bytes([li, 0xDD]) * (hidden * hidden))

        # Per-expert deterministic unique bytes so axis-0 EP slicing is verified byte-for-byte
        up_rows = [bytes([((li * 31 + e * 7 + k) % 256) for k in range(inter * (hidden // 2))]) for e in range(num_experts)]
        up_s_rows = [bytes([((li * 17 + e * 5 + k) % 256) for k in range(inter * (hidden // 32))]) for e in range(num_experts)]
        dn_rows = [bytes([((li * 23 + e * 11 + k) % 256) for k in range(hidden * (inter // 2))]) for e in range(num_experts)]
        dn_s_rows = [bytes([((li * 13 + e * 3 + k) % 256) for k in range(hidden * (inter // 32))]) for e in range(num_experts)]
        norm_rows = [struct.pack(f"<{hidden}f", *[float(li * 100 + e) + 0.001 * h for h in range(hidden)]) for e in range(num_experts)]

        specs = [
            (f"layers.{li}.feed_forward.up_proj", "U8", [num_experts, inter, hidden // 2], b"".join(up_rows)),
            (f"layers.{li}.feed_forward.up_proj_scale", "U8", [num_experts, inter, hidden // 32], b"".join(up_s_rows)),
            (f"layers.{li}.feed_forward.down_proj", "U8", [num_experts, hidden, inter // 2], b"".join(dn_rows)),
            (f"layers.{li}.feed_forward.down_proj_scale", "U8", [num_experts, hidden, inter // 32], b"".join(dn_s_rows)),
            (f"layers.{li}.feed_forward.expert_output_norm.scale", "F32", [num_experts, hidden], b"".join(norm_rows)),
        ]
        for tname, dtype, shape, raw in specs:
            moe_tensors[tname] = (dtype, shape, raw)
            expected_routed[tname] = raw

    _write_safetensors(root / "model-00003-of-00003.safetensors", moe_tensors)

    weight_map: dict[str, str] = {}
    for k in top_tensors:
        weight_map[k] = "model-00001-of-00003.safetensors"
    for k in l0_tensors:
        weight_map[k] = "model-00002-of-00003.safetensors"
    for k in moe_tensors:
        weight_map[k] = "model-00003-of-00003.safetensors"
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root, expected_routed


class TestErgoSlicer(unittest.TestCase):
    def test_prepare_ergo_gpu_and_mac_ep1_ep2_and_resumable_skip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hybridafd_ergo_slicer_") as td:
            td_path = Path(td)
            src_dir, expected_routed = _make_synthetic_ergo_repo(td_path / "raw_ergo", num_experts=8, hidden=64, inter=32)

            # Synthetic Ergo-dspark drafter dir
            dspark_dir = td_path / "raw_dspark"
            dspark_dir.mkdir()
            (dspark_dir / "config.json").write_text('{"model_type":"ergo_dspark","num_hidden_layers":5}\n', encoding="utf-8")
            _write_safetensors(dspark_dir / "model.safetensors", {"dspark.head": ("BF16", [16], b"\x01\x02" * 16)})

            # 1. GPU role: start_layer=2 -> L0 dense + L1 full MoE local, L2..L3 non-routed only (routed omitted!)
            gpu_dry = prepare_ergo.prepare_gpu(src_dir, td_path / "gpu_out", start_layer=2, dspark_dir=dspark_dir, hardlink_local=False, dry_run=True)
            self.assertTrue(gpu_dry["ok"])
            self.assertEqual(gpu_dry["role"], "gpu")
            self.assertEqual(gpu_dry["omitted_tensors"], 10)  # 2 remote layers (L2, L3) * 5 routed tensors
            self.assertFalse((td_path / "gpu_out").exists())

            gpu_res = prepare_ergo.prepare_gpu(src_dir, td_path / "gpu_out", start_layer=2, dspark_dir=dspark_dir, hardlink_local=False, dry_run=False)
            self.assertTrue(gpu_res["ok"])
            self.assertEqual(gpu_res["files"], 4)  # top, layer-00, layer-01, upper-nonrouted
            self.assertEqual(gpu_res["omitted_tensors"], 10)
            self.assertIn("model.safetensors", gpu_res["dspark_files"])
            self.assertTrue((td_path / "gpu_out" / "dspark" / "model.safetensors").is_file())
            self.assertTrue((td_path / "gpu_out" / "config.json").is_file())

            gpu_idx = json.loads((td_path / "gpu_out" / "model.safetensors.index.json").read_text(encoding="utf-8"))
            wmap = gpu_idx["weight_map"]
            self.assertEqual(wmap["tok_embeddings.weight"], "model-top.safetensors")
            self.assertEqual(wmap["layers.0.feed_forward.up_proj.weight"], "model-layer-00.safetensors")
            self.assertEqual(wmap["layers.1.feed_forward.up_proj"], "model-layer-01.safetensors")
            self.assertEqual(wmap["layers.2.attention.wqkv.weight"], "model-upper-nonrouted.safetensors")
            self.assertEqual(wmap["layers.3.feed_forward.gate_kernel"], "model-upper-nonrouted.safetensors")
            for li in (2, 3):
                for suf in prepare_ergo.ROUTED_SUFFIXES:
                    self.assertNotIn(f"layers.{li}.{suf}", wmap)

            # Verify exact byte total matches sum of output safetensors file sizes
            gpu_actual_bytes = sum((td_path / "gpu_out" / fn).stat().st_size for fn in set(wmap.values()))
            self.assertEqual(gpu_res["total_bytes"], gpu_actual_bytes)
            self.assertEqual(gpu_idx["metadata"]["total_size"], gpu_actual_bytes)

            # 2. Mac role EP=1: start_layer=2 -> L2..L3 routed tensors only, exact full shapes & bytes
            mac_ep1_dir = td_path / "mac_ep1"
            ep1_res = prepare_ergo.prepare_mac(src_dir, mac_ep1_dir, start_layer=2, ep_world=1, ep_rank=0, dry_run=False)
            self.assertTrue(ep1_res["ok"])
            self.assertEqual(ep1_res["remote_layers"], 2)
            self.assertEqual(ep1_res["ep_world"], 1)
            self.assertEqual(ep1_res["e_start"], 0)
            self.assertEqual(ep1_res["e_count"], 8)
            self.assertEqual(ep1_res["files"], 2)

            ep1_actual_bytes = 0
            for li in (2, 3):
                p = mac_ep1_dir / f"model-mac-layer-{li:02d}.safetensors"
                self.assertTrue(p.is_file())
                ep1_actual_bytes += p.stat().st_size
                hdr, _ = prepare_ergo.read_safetensors_header(p)
                self.assertEqual(hdr["__metadata__"]["hybridafd_ep_world"], "1")
                self.assertEqual(hdr["__metadata__"]["hybridafd_ep_rank"], "0")
                for suf in prepare_ergo.ROUTED_SUFFIXES:
                    tname = f"layers.{li}.{suf}"
                    meta, data = _read_tensor_bytes(p, tname)
                    self.assertEqual(meta["shape"][0], 8)
                    self.assertEqual(data, expected_routed[tname])
            self.assertEqual(ep1_res["total_bytes"], ep1_actual_bytes)

            # 3. Mac role EP=2 Rank 0 and Rank 1: axis-0 half slices concatenate byte-for-byte to full tensor!
            mac_r0_dir = td_path / "mac_ep2_r0"
            mac_r1_dir = td_path / "mac_ep2_r1"
            r0_res = prepare_ergo.prepare_mac(src_dir, mac_r0_dir, start_layer=2, ep_world=2, ep_rank=0, dry_run=False)
            r1_res = prepare_ergo.prepare_mac(src_dir, mac_r1_dir, start_layer=2, ep_world=2, ep_rank=1, dry_run=False)
            self.assertEqual((r0_res["e_start"], r0_res["e_count"]), (0, 4))
            self.assertEqual((r1_res["e_start"], r1_res["e_count"]), (4, 4))
            self.assertEqual(r0_res["total_bytes"], r1_res["total_bytes"])

            for li in (2, 3):
                p0 = mac_r0_dir / f"model-mac-layer-{li:02d}.safetensors"
                p1 = mac_r1_dir / f"model-mac-layer-{li:02d}.safetensors"
                hdr0, _ = prepare_ergo.read_safetensors_header(p0)
                hdr1, _ = prepare_ergo.read_safetensors_header(p1)
                self.assertEqual(hdr0["__metadata__"]["hybridafd_ep_rank"], "0")
                self.assertEqual(hdr1["__metadata__"]["hybridafd_ep_rank"], "1")
                for suf in prepare_ergo.ROUTED_SUFFIXES:
                    tname = f"layers.{li}.{suf}"
                    m0, d0 = _read_tensor_bytes(p0, tname)
                    m1, d1 = _read_tensor_bytes(p1, tname)
                    self.assertEqual(m0["shape"][0], 4)
                    self.assertEqual(m1["shape"][0], 4)
                    self.assertEqual(len(d0), len(d1))
                    self.assertEqual(d0 + d1, expected_routed[tname])
                    self.assertNotEqual(d0, d1)

            # 4. Resumable skip: re-running prepare_mac leaves existing matching files untouched (same inode & mtime_ns!)
            l2_r0 = mac_r0_dir / "model-mac-layer-02.safetensors"
            st_before = l2_r0.stat()
            r0_rerun = prepare_ergo.prepare_mac(src_dir, mac_r0_dir, start_layer=2, ep_world=2, ep_rank=0, dry_run=False)
            st_after = l2_r0.stat()
            self.assertEqual(r0_rerun["total_bytes"], r0_res["total_bytes"])
            self.assertEqual(st_before.st_ino, st_after.st_ino)
            self.assertEqual(st_before.st_mtime_ns, st_after.st_mtime_ns)

            # 5. Config-driven remote_layers, nonexistent --dspark-dir, path traversal, and header cap guards
            self.assertEqual(gpu_res["remote_layers"], 2)  # 4 layers in config - start_layer 2
            with self.assertRaises(FileNotFoundError):
                prepare_ergo.prepare_gpu(
                    src_dir, td_path / "gpu_bad_ds", start_layer=2,
                    dspark_dir=td_path / "does_not_exist", hardlink_local=False, dry_run=True,
                )

            bad_hdr = td_path / "oversized_hdr.safetensors"
            bad_hdr.write_bytes(struct.pack("<Q", prepare_ergo.MAX_META_LIMIT + 1))
            with self.assertRaises(ValueError):
                prepare_ergo.read_safetensors_header(bad_hdr)

            # P1-5 regression: --out == --src must fail closed without deleting any source shard
            first_shard = sorted(src_dir.glob("*.safetensors"))[0]
            shard_before = first_shard.read_bytes()
            with self.assertRaises(ValueError):
                prepare_ergo.prepare_gpu(src_dir, src_dir, start_layer=1, dspark_dir=None, hardlink_local=True, dry_run=False)
            with self.assertRaises(ValueError):
                prepare_ergo.prepare_mac(src_dir, src_dir, start_layer=1, ep_world=1, ep_rank=0, dry_run=False)
            self.assertEqual(first_shard.read_bytes(), shard_before)

            trav_dir = td_path / "trav_src"
            trav_dir.mkdir()
            (trav_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"x": "../raw_ergo/model-00001-of-00003.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                prepare_ergo.build_tensor_catalog(trav_dir)


class TestErgoCatalogAndPlanner(unittest.TestCase):
    def test_catalog_ergo_entry_fields_and_planner_solvability(self) -> None:
        cat = Catalog.load()
        m = cat.get_model("ergo-1.1t-mxfp4")
        self.assertEqual(m["upstream_repo"], "Amazon-FMR/Ergo")
        self.assertEqual(m["public_release"], "0.3.0")
        self.assertEqual(m["layers"], 64)
        self.assertEqual(m["quant_family"], "mxfp4")
        self.assertEqual(m["engram_gib"], 0.0)
        self.assertEqual(m["kv_gib_per_131k_slot"], 8.0)
        self.assertEqual(m["drafter"]["repo"], "Amazon-FMR/Ergo-dspark")
        self.assertEqual(m["drafter"]["block"], 8)
        self.assertEqual(len(m["measured_receipts"]), 2)

        arch = m["architecture"]
        self.assertEqual(arch["model_type"], "ergo")
        self.assertEqual(arch["hidden_size"], 8192)
        self.assertEqual(arch["moe_intermediate_size"], 4096)
        self.assertEqual(arch["num_experts"], 256)
        self.assertEqual(arch["num_experts_per_tok"], 8)
        self.assertEqual(arch["dense_layers"], 1)
        self.assertEqual(arch["kv_kib_per_token"], 64)
        self.assertEqual(arch["max_context_tokens"], 1048576)

        # Layer stats: L0 dense + 63 MoE layers (L1..L63)
        moe_idx = model_moe_layer_indices(m)
        self.assertEqual(len(moe_idx), 63)
        self.assertEqual(moe_idx[0], 1)
        self.assertEqual(moe_idx[-1], 63)
        st16 = model_layer_stats(m, 16)
        self.assertEqual(st16["local_moe_layers"], 15)
        self.assertEqual(st16["remote_moe_layers"], 48)
        self.assertEqual(st16["remote_start_layer"], 16)

        # Live planner solvability at min_rtx_gib / 512G Mac
        mac_p = {"total_ram_gib": 512.0, "usable_wired_gib": 440.0, "wired_limit_mb": 0, "swap_used_mb": 0.0, "nic": {"speed_gbps": 10.0}}
        rtx_p = {"cuda_arch": "sm_120", "total_vram_gib": 192.0, "gpu_count": 2, "host_ram_gib": 64.0, "docker_ok": True, "nvidia_runtime_ok": True, "nic": {"speed_gbps": 10.0}}
        ev = evaluate_model(cat, m, mac_p, rtx_p, optimize="balanced")
        self.assertTrue(ev["compatible"], ev["reasons"])
        self.assertTrue(ev["mac_512gb_active"])

    def _run_cli_plan(self, *cli_args: str) -> dict[str, object]:
        proc = subprocess.run(
            [str(REPO_ROOT / "hybridafd"), "plan", *cli_args, "--json"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return json.loads(proc.stdout)

    def test_ergo_hero_splits_and_certified_presets(self) -> None:
        # 1. 2x RTX PRO 6000 (192 GiB) + 1x 512G Mac -> K=16 (certified anchor preset!)
        p1 = self._run_cli_plan("--model", "ergo-1.1t-mxfp4", "--vram", "192", "--gpus", "2", "--mac-ram", "512")
        s1 = p1["selected"]
        self.assertTrue(s1["fits"])
        self.assertEqual(s1["split"]["local_layers"], 16)
        self.assertEqual(s1["split"]["local_moe_layers"], 15)
        self.assertEqual(s1["split"]["remote_layers"], 48)
        self.assertEqual(s1["split"]["engram_host_ram_gib"], 0.0)
        self.assertEqual(s1["performance"]["source"], "measured")
        self.assertAlmostEqual(s1["performance"]["tok_s"], 33.5, places=2)
        self.assertEqual(
            s1["performance"]["receipt"],
            "benchmarks/receipts/workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json",
        )
        self.assertIn("prepare_ergo.py", s1["commands"]["gpu_prepare"])
        self.assertIn("--weights ~/models/ergo-1.1t-mxfp4-mac-prepared", s1["commands"]["mac_worker"])
        self.assertIn("Amazon-FMR/Ergo-dspark", s1["commands"]["drafter_download"])

        # 1b. Same without --gpus 2 (default gpus=1) at 131K context solves cleanly at K=16 (unmeasured for 1 GPU)
        p1b = self._run_cli_plan("--model", "ergo-1.1t-mxfp4", "--vram", "192", "--mac-ram", "512", "--context", "131072")
        self.assertTrue(p1b["selected"]["fits"])
        self.assertEqual(p1b["selected"]["split"]["local_layers"], 16)
        self.assertEqual(p1b["selected"]["performance"]["source"], "unmeasured")

        # 2a. 2x RTX PRO 6000 (192 GiB) + 2x 512G Mac EP=2 at 131K -> K=16 (unmeasured at K=16; K=9 is 1M anchor)
        p2a = self._run_cli_plan("--model", "ergo-1.1t-mxfp4", "--vram", "192", "--gpus", "2", "--mac-ram", "512", "--mac-count", "2", "--context", "131072")
        s2a = p2a["selected"]
        self.assertTrue(s2a["fits"])
        self.assertEqual(s2a["hardware"]["mac_count"], 2)
        self.assertIn(s2a["split"]["local_layers"], (15, 16))
        self.assertEqual(s2a["performance"]["source"], "unmeasured")
        self.assertIn("--ep-world 2 --ep-rank 0", s2a["commands"]["mac_prepare_rank0"])
        self.assertIn("--ep-world 2 --ep-rank 1", s2a["commands"]["mac_prepare_rank1"])
        self.assertIn("--weights ~/models/ergo-1.1t-mxfp4-mac-r0", s2a["commands"]["mac_worker_rank0"])
        self.assertIn("--weights ~/models/ergo-1.1t-mxfp4-mac-r1", s2a["commands"]["mac_worker_rank1"])

        # 2b. 2x RTX PRO 6000 (192 GiB) + 2x 256G Mac EP=2 (dual_10gbe_striped) -> K=16, <= 215 GiB/Mac!
        p2b = self._run_cli_plan(
            "--model", "ergo-1.1t-mxfp4", "--vram", "192", "--gpus", "2",
            "--mac-ram", "256", "--mac-count", "2", "--link-topology", "dual_10gbe_striped",
            "--context", "131072",
        )
        s2b = p2b["selected"]
        self.assertTrue(s2b["fits"])
        self.assertIn(s2b["split"]["local_layers"], (15, 16))
        self.assertLessEqual(s2b["split"]["mac_total_gib"], 215.0)
        self.assertEqual(s2b["performance"]["source"], "unmeasured")
        self.assertIn("--link-topology dual_10gbe_striped", s2b["commands"]["gpu_serve"])

        # 2c. Direct compute_split supports dual_40g_usb4 and single_40g_usb4 topologies cleanly
        cat = Catalog.load()
        ergo = cat.get_model("ergo-1.1t-mxfp4")
        sp_usb4 = compute_split(
            ergo, total_vram_gib=192.0, gpus=2, gpu_arch="sm_120",
            mac_ram_gib=256.0, mac_count=2, link_topology="dual_40g_usb4",
        )
        self.assertTrue(sp_usb4["fits"])
        self.assertEqual(sp_usb4["split"]["local_layers"], 16)
        self.assertIn("--link-topology dual_40g_usb4", sp_usb4["commands"]["mac_worker_rank0"])
        self.assertIn("--link-topology dual_40g_usb4", sp_usb4["commands"]["gpu_serve"])

        # 2d. CLI serve/worker accept ergo-1.1t-mxfp4 with EP=2 and dual_10gbe_striped / dual_40g_usb4 (dry-run)
        for topo in ("dual_10gbe_striped", "dual_40g_usb4"):
            proc_w = subprocess.run(
                [
                    str(REPO_ROOT / "hybridafd"), "worker", "--model", "ergo-1.1t-mxfp4",
                    "--weights", "/tmp/ergo-mac-r0", "--local-layers", "16", "--ep-world", "2", "--ep-rank", "0",
                    "--link-topology", topo, "--token", "test-tok", "--dry-run", "--json",
                ],
                capture_output=True, text=True, cwd=str(REPO_ROOT), check=False,
            )
            self.assertEqual(proc_w.returncode, 0, f"worker {topo} failed:\n{proc_w.stdout}\n{proc_w.stderr}")
            proc_s = subprocess.run(
                [
                    str(REPO_ROOT / "hybridafd"), "serve", "--model", "ergo-1.1t-mxfp4",
                    "--weights", "/tmp/ergo-gpu-prepared", "--local-layers", "16", "--gpus", "2",
                    "--worker", "198.51.100.10:29950", "--worker-peer1", "198.51.100.11:29950",
                    "--link-topology", topo, "--skip-worker-probe", "--dry-run", "--json",
                ],
                capture_output=True, text=True, cwd=str(REPO_ROOT), check=False,
            )
            self.assertEqual(proc_s.returncode, 0, f"serve {topo} failed:\n{proc_s.stdout}\n{proc_s.stderr}")

        # 3. 2x RTX PRO 6000 (192 GiB) + 2x 512G Mac EP=2 @ 1M context (1048576) -> 64 GiB KV!
        p3 = self._run_cli_plan(
            "--model", "ergo-1.1t-mxfp4", "--vram", "192", "--gpus", "2",
            "--mac-ram", "512", "--mac-count", "2", "--context", "1048576", "--slots", "1",
        )
        s3 = p3["selected"]
        self.assertTrue(s3["fits"])
        self.assertGreaterEqual(s3["split"]["local_layers"], 8)
        self.assertLessEqual(s3["split"]["local_layers"], 10)
        self.assertEqual(s3["split"]["local_moe_layers"], s3["split"]["local_layers"] - 1)
        self.assertEqual(s3["split"]["remote_layers"], 64 - s3["split"]["local_layers"])
        self.assertEqual(s3["split"]["kv_cache_gib"], 64.0)
        self.assertLessEqual(s3["split"]["gpu_total_gib"], s3["hardware"]["usable_vram_gib"] + 0.05)
        self.assertLessEqual(s3["split"]["mac_total_gib"], 440.0)
        self.assertIn(s3["performance"]["source"], ("measured", "unmeasured"))

        # 4. 2x DGX Spark (243 GiB VRAM, sm_121) + 1x 512G Mac & 2x 256G Mac -> fits cleanly (K=19 via compute_split)
        p4 = self._run_cli_plan(
            "--model", "ergo-1.1t-mxfp4", "--vram", "243", "--gpus", "2",
            "--gpu-arch", "sm_121", "--mac-ram", "512",
        )
        s4 = p4["selected"]
        self.assertTrue(s4["fits"])
        self.assertGreaterEqual(s4["split"]["local_layers"], 16)
        self.assertLessEqual(s4["split"]["local_layers"], 23)
        self.assertEqual(s4["split"]["local_moe_layers"], s4["split"]["local_layers"] - 1)
        self.assertEqual(s4["split"]["remote_layers"], 64 - s4["split"]["local_layers"])
        self.assertEqual(s4["performance"]["source"], "unmeasured")
        self.assertIsNone(s4["performance"]["tok_s"])

        sp_dgx = compute_split(
            ergo, total_vram_gib=243.0, gpus=2, gpu_arch="sm_121",
            mac_ram_gib=512.0, mac_count=1,
        )
        self.assertTrue(sp_dgx["fits"])
        self.assertEqual(sp_dgx["split"]["local_layers"], 19)

        p4_ep2 = self._run_cli_plan(
            "--model", "ergo-1.1t-mxfp4", "--vram", "243", "--gpus", "2",
            "--gpu-arch", "sm_121", "--mac-ram", "256", "--mac-count", "2",
        )
        self.assertTrue(p4_ep2["selected"]["fits"])
        self.assertGreaterEqual(p4_ep2["selected"]["split"]["local_layers"], 16)
        self.assertLessEqual(p4_ep2["selected"]["split"]["mac_total_gib"], 215.0)
        self.assertEqual(p4_ep2["selected"]["performance"]["source"], "unmeasured")

    def test_zero_regressions_on_deepseek_v41_flash_planning(self) -> None:
        res_preset = run_plan_cmd(SimpleNamespace(preset="2x-rtx6000-2mac-tb5-dsv41", list_presets=False))
        self.assertTrue(res_preset["ok"])
        self.assertEqual(res_preset["selected"]["split"]["local_layers"], 22)
        self.assertEqual(res_preset["selected"]["performance"]["source"], "measured")
        self.assertGreater(res_preset["selected"]["performance"]["tok_s"], 100.0)

        res_custom = run_plan_cmd(
            SimpleNamespace(
                preset=None, list_presets=False, vram=128.0, gpus=2,
                mac_ram=512.0, gpu_arch="sm_120", model="deepseek-v41-flash",
            )
        )
        self.assertTrue(res_custom["ok"])
        self.assertEqual(res_custom["selected"]["performance"]["source"], "unmeasured")
        self.assertIsNone(res_custom["selected"]["performance"]["tok_s"])

    @unittest.skipUnless(shutil.which("zig") is not None, "zig not installed on host")
    def test_ergo_coordinator_zig_unit_tests_pass(self) -> None:
        for rel in ("coordinators/ergo/c_abi.zig", "coordinators/ergo/dspark_adaptive.zig"):
            proc = subprocess.run(
                ["zig", "test", str(REPO_ROOT / rel)],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{rel} failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
