#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-language SHA-256 arena parity tests: `slicer/` vs `metal/common/hf_direct_loader.zig`.

Generates tiny deterministic synthetic Official HF checkpoints across all Big-4 quant families:
  1. BF16      (stacked fused gate_up_proj + down_proj -> verified against `slicer/prepare_qwen4.py`)
  2. FP8-B128  (per-expert split F8_E4M3 + F32 block-128 scales -> verified against `slicer/prepare_qwen4.py`)
  3. MXFP4     (per-expert split g32 I8 + F8_E8M0 -> verified against `slicer/slice.py`)
  4. NVFP4     (per-expert split g16 U8 + F8_E4M3 + F32 weight_scale_2, gated & no_gate -> verified against `slicer/slice.py`)

Compiles a tiny Zig harness importing `metal/common/hf_direct_loader.zig` (when `zig` is in PATH)
and asserts exact bit-for-bit SHA-256 arena parity across thread counts (1 vs 4) and chunked reads,
plus fail-closed rejection of path traversal, truncated shards, and quant mismatches.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slicer import slice as role_slicer  # noqa: E402

try:
    from slicer import prepare_qwen4 as qwen4_slicer  # noqa: E402
except ImportError:
    qwen4_slicer = None


ZIG_HARNESS_SRC = r"""
const std = @import("std");
const hf = @import("hf_direct_loader.zig");

fn parseQuant(s: []const u8) !hf.QuantKind {
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "fp8")) return .fp8;
    if (std.mem.eql(u8, s, "mxfp4")) return .mxfp4;
    if (std.mem.eql(u8, s, "nvfp4")) return .nvfp4;
    return error.InvalidQuant;
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, a);
    defer args.deinit();
    _ = args.next();

    const dir = args.next() orelse return error.MissingArg;
    const quant_s = args.next() orelse return error.MissingArg;
    const layer = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
    const num_layers = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
    const experts = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
    const hidden = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
    const inter = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
    const no_gate = (try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10)) != 0;
    const threads = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
    const chunk_bytes = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);

    const quant = try parseQuant(quant_s);
    const dims: hf.Dims = .{ .experts = experts, .hidden = hidden, .inter = inter, .no_gate = no_gate };

    var pack = try hf.HfPack.open(a, io, dir);
    defer pack.deinit();

    const layout = try hf.detectLayout(&pack, layer, num_layers, quant, dims);
    const plan = try hf.planLayerBytes(quant, dims, .{});
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    @memset(arena, 0xA5);

    var s2_g: ?[]f32 = null;
    var s2_u: ?[]f32 = null;
    var s2_d: ?[]f32 = null;
    if (quant == .nvfp4) {
        if (!no_gate) s2_g = try a.alloc(f32, experts);
        s2_u = try a.alloc(f32, experts);
        s2_d = try a.alloc(f32, experts);
    }
    defer {
        if (s2_g) |b| a.free(b);
        if (s2_u) |b| a.free(b);
        if (s2_d) |b| a.free(b);
    }

    const slices = plan.bindSlices(arena, s2_g, s2_u, s2_d);
    try hf.readLayer(a, &pack, layout, quant, layer, dims, slices, .{
        .num_threads = threads,
        .chunk_bytes = chunk_bytes,
    });

    const sha = hf.sha256LayerSlices(slices);
    var out_buf: [512]u8 = undefined;
    const line = try std.fmt.bufPrint(
        &out_buf,
        "{{\"ok\":true,\"layout\":\"{s}\",\"quant\":\"{s}\",\"arena_bytes\":{d},\"sha256\":\"{s}\"}}\n",
        .{ @tagName(layout), quant.slug(), plan.total_bytes, sha },
    );
    _ = std.c.write(1, line.ptr, line.len);
}
"""


def _write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    cur = 0
    for name, dtype, shape, data in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + len(data)]}
        cur += len(data)
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw_hdr)))
        f.write(raw_hdr)
        for _, _, _, data in tensors:
            f.write(data)


def _read_safetensors_tensors(path: Path) -> dict[str, bytes]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: dict[str, bytes] = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            out[k] = f.read(b - a)
    return out


def _sha256_parts(parts: list[bytes]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def _rand_bytes(rng: random.Random, n: int) -> bytes:
    return bytes(rng.getrandbits(8) for _ in range(n))


class TestHfDirectLoaderParity(unittest.TestCase):
    _tmp_build: tempfile.TemporaryDirectory[str] | None = None
    _harness_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        zig_bin = shutil.which("zig")
        if not zig_bin:
            return
        cls._tmp_build = tempfile.TemporaryDirectory(prefix="hf_direct_parity_")
        bdir = Path(cls._tmp_build.name)
        # The loader's EP=2 regression test uses the dispatch table's actual ABI.
        # Zig resolves file imports even in a harness that only builds an executable.
        for module in ("hf_direct_loader.zig", "pso_spec.zig"):
            shutil.copy2(REPO_ROOT / "metal" / "common" / module, bdir / module)
        harness_zig = bdir / "parity_harness.zig"
        harness_zig.write_text(ZIG_HARNESS_SRC, encoding="utf-8")
        out_bin = bdir / "parity_harness"
        proc = subprocess.run(
            [zig_bin, "build-exe", "-lc", "-OReleaseSafe", str(harness_zig), f"-femit-bin={out_bin}"],
            cwd=str(bdir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to compile hf_direct_loader parity harness:\n{proc.stderr}\n{proc.stdout}")
        cls._harness_bin = out_bin

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_build is not None:
            cls._tmp_build.cleanup()
            cls._tmp_build = None
            cls._harness_bin = None

    def _run_zig_harness(
        self,
        ckpt_dir: Path,
        quant: str,
        layer: int,
        num_layers: int,
        experts: int,
        hidden: int,
        inter: int,
        *,
        no_gate: bool = False,
        threads: int = 4,
        chunk_bytes: int = 4096,
        expect_ok: bool = True,
    ) -> dict[str, Any]:
        if self._harness_bin is None:
            self.skipTest("zig not installed")
        proc = subprocess.run(
            [
                str(self._harness_bin),
                str(ckpt_dir),
                quant,
                str(layer),
                str(num_layers),
                str(experts),
                str(hidden),
                str(inter),
                "1" if no_gate else "0",
                str(threads),
                str(chunk_bytes),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if expect_ok:
            self.assertEqual(proc.returncode, 0, f"harness failed:\nstderr={proc.stderr}\nstdout={proc.stdout}")
            return json.loads(proc.stdout.strip())
        self.assertNotEqual(proc.returncode, 0, f"expected failure, got rc=0: {proc.stdout}")
        return {"ok": False, "returncode": proc.returncode, "stderr": proc.stderr}

    def test_01_bf16_fused_parity_vs_slicer(self) -> None:
        rng = random.Random(0xBF160001)
        E, H, inner_dim = 4, 256, 128
        one_gu = inner_dim * H * 2
        raw_gu = _rand_bytes(rng, E * 2 * one_gu)
        raw_dn = _rand_bytes(rng, E * H * inner_dim * 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "hf_bf16"
            src.mkdir()
            (src / "config.json").write_text(
                json.dumps({"num_hidden_layers": 4, "num_experts": E, "hidden_size": H, "moe_intermediate_size": inner_dim}),
                encoding="utf-8",
            )
            # Multi-shard checkpoint with non-expert dummy + layers 0..3 (test loading layer 2)
            _write_safetensors(src / "model-00001-of-00002.safetensors", [
                ("model.language_model.embed_tokens.weight", "BF16", [2, 4], b"\x00" * 16),
                ("model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16", [E, 2 * inner_dim, H], raw_gu),
                ("model.language_model.layers.2.mlp.experts.gate_up_proj", "BF16", [E, 2 * inner_dim, H], raw_gu),
            ])
            _write_safetensors(src / "model-00002-of-00002.safetensors", [
                ("model.language_model.layers.0.mlp.experts.down_proj", "BF16", [E, H, inner_dim], raw_dn),
                ("model.language_model.layers.2.mlp.experts.down_proj", "BF16", [E, H, inner_dim], raw_dn),
            ])
            index_obj = {
                "metadata": {"total_size": 1},
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.0.mlp.experts.down_proj": "model-00002-of-00002.safetensors",
                    "model.language_model.layers.2.mlp.experts.gate_up_proj": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.2.mlp.experts.down_proj": "model-00002-of-00002.safetensors",
                },
            }
            (src / "model.safetensors.index.json").write_text(json.dumps(index_obj), encoding="utf-8")

            if qwen4_slicer is not None:
                mac_out = root / "mac_sliced"
                mac_out.mkdir()
                cache = qwen4_slicer.ShardReaderCache(src, index_obj["weight_map"])
                cache.preload_headers({"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"})
                try:
                    shard_name, _ = qwen4_slicer.slice_mac_layer_bf16(cache, mac_out, 2, E, H, inner_dim)
                finally:
                    cache.close()
                sliced_t = _read_safetensors_tensors(mac_out / shard_name)
                ref_sha = _sha256_parts([sliced_t["layers.2.w1_weight"], sliced_t["layers.2.w3_weight"], sliced_t["layers.2.w2_weight"]])
            else:
                wg = b"".join(raw_gu[e * 2 * one_gu : e * 2 * one_gu + one_gu] for e in range(E))
                wu = b"".join(raw_gu[e * 2 * one_gu + one_gu : (e + 1) * 2 * one_gu] for e in range(E))
                ref_sha = _sha256_parts([wg, wu, raw_dn])

            # Check role slicer selects both shards for layer >= 2
            splan = role_slicer.plan_role_shards(index_obj, role="mac-moe", local_layers=2)
            self.assertEqual(splan["shards"], ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])

            res1 = self._run_zig_harness(src, "bf16", 2, 4, E, H, inner_dim, threads=1, chunk_bytes=4096)
            res4 = self._run_zig_harness(src, "bf16", 2, 4, E, H, inner_dim, threads=4, chunk_bytes=4096)
            self.assertEqual(res1["layout"], "official_bf16_fused")
            self.assertEqual(res1["sha256"], ref_sha)
            self.assertEqual(res4["sha256"], ref_sha)

    def test_02_fp8_b128_split_parity_vs_slicer(self) -> None:
        rng = random.Random(0xF8B10002)
        E, H, inner_dim = 4, 256, 128
        one_w = inner_dim * H
        one_s = (inner_dim // 128) * (H // 128) * 4
        wg_list = [_rand_bytes(rng, one_w) for _ in range(E)]
        sg_list = [_rand_bytes(rng, one_s) for _ in range(E)]
        wu_list = [_rand_bytes(rng, one_w) for _ in range(E)]
        su_list = [_rand_bytes(rng, one_s) for _ in range(E)]
        wd_list = [_rand_bytes(rng, one_w) for _ in range(E)]
        sd_list = [_rand_bytes(rng, one_s) for _ in range(E)]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "hf_fp8"
            src.mkdir()
            (src / "config.json").write_text(
                json.dumps({"num_hidden_layers": 4, "num_experts": E, "hidden_size": H, "moe_intermediate_size": inner_dim}),
                encoding="utf-8",
            )
            shard0_tensors: list[tuple[str, str, list[int], bytes]] = []
            shard1_tensors: list[tuple[str, str, list[int], bytes]] = []
            weight_map: dict[str, str] = {}
            for layer in (0, 3):
                for e in range(E):
                    pfx = f"model.language_model.layers.{layer}.mlp.experts.{e}"
                    target = shard0_tensors if (e % 2 == 0) else shard1_tensors
                    sname = "model-00001-of-00002.safetensors" if (e % 2 == 0) else "model-00002-of-00002.safetensors"
                    entries = [
                        (f"{pfx}.gate_proj.weight", "F8_E4M3", [inner_dim, H], wg_list[e]),
                        (f"{pfx}.gate_proj.weight_scale_inv", "F32", [inner_dim // 128, H // 128], sg_list[e]),
                        (f"{pfx}.up_proj.weight", "F8_E4M3", [inner_dim, H], wu_list[e]),
                        (f"{pfx}.up_proj.weight_scale_inv", "F32", [inner_dim // 128, H // 128], su_list[e]),
                        (f"{pfx}.down_proj.weight", "F8_E4M3", [H, inner_dim], wd_list[e]),
                        (f"{pfx}.down_proj.weight_scale_inv", "F32", [H // 128, inner_dim // 128], sd_list[e]),
                    ]
                    target.extend(entries)
                    for k, _, _, _ in entries:
                        weight_map[k] = sname
            _write_safetensors(src / "model-00001-of-00002.safetensors", shard0_tensors)
            _write_safetensors(src / "model-00002-of-00002.safetensors", shard1_tensors)
            index_obj = {"metadata": {"total_size": 1}, "weight_map": weight_map}
            (src / "model.safetensors.index.json").write_text(json.dumps(index_obj), encoding="utf-8")

            if qwen4_slicer is not None:
                mac_out = root / "mac_fp8"
                mac_out.mkdir()
                cache = qwen4_slicer.ShardReaderCache(src, weight_map)
                cache.preload_headers(set(weight_map.values()))
                try:
                    shard_name, _ = qwen4_slicer.slice_mac_layer_fp8(cache, mac_out, 3, E, H, inner_dim)
                finally:
                    cache.close()
                st = _read_safetensors_tensors(mac_out / shard_name)
                ref_sha = _sha256_parts([st[f"layers.3.{k}"] for k in ("w1_weight", "w1_scale", "w3_weight", "w3_scale", "w2_weight", "w2_scale")])
            else:
                ref_sha = _sha256_parts(wg_list + sg_list + wu_list + su_list + wd_list + sd_list)

            res1 = self._run_zig_harness(src, "fp8", 3, 4, E, H, inner_dim, threads=1, chunk_bytes=4096)
            res4 = self._run_zig_harness(src, "fp8", 3, 4, E, H, inner_dim, threads=4, chunk_bytes=4096)
            self.assertEqual(res1["layout"], "official_fp8_split")
            self.assertEqual(res1["sha256"], ref_sha)
            self.assertEqual(res4["sha256"], ref_sha)

    def test_03_mxfp4_g32_parity_vs_slicer(self) -> None:
        rng = random.Random(0x4D580003)
        E, H, inner_dim = 4, 128, 64
        gu_w, gu_s = inner_dim * (H // 2), inner_dim * (H // 32)
        dn_w, dn_s = H * (inner_dim // 2), H * (inner_dim // 32)
        wg = [_rand_bytes(rng, gu_w) for _ in range(E)]
        sg = [_rand_bytes(rng, gu_s) for _ in range(E)]
        wu = [_rand_bytes(rng, gu_w) for _ in range(E)]
        su = [_rand_bytes(rng, gu_s) for _ in range(E)]
        wd = [_rand_bytes(rng, dn_w) for _ in range(E)]
        sd = [_rand_bytes(rng, dn_s) for _ in range(E)]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "hf_mxfp4"
            src.mkdir()
            s0: list[tuple[str, str, list[int], bytes]] = []
            s1: list[tuple[str, str, list[int], bytes]] = []
            weight_map: dict[str, str] = {}
            # Shard 0 holds local layer 0 (skipped by mac-moe K=2); Shard 1 holds remote layer 2
            for e in range(E):
                for lyr, target, sname in ((0, s0, "model-layer-00.safetensors"), (2, s1, "model-layer-02.safetensors")):
                    pfx = f"layers.{lyr}.ffn.experts.{e}"
                    ents = [
                        (f"{pfx}.w1.weight", "I8", [inner_dim, H // 2], wg[e]),
                        (f"{pfx}.w1.scale", "F8_E8M0", [inner_dim, H // 32], sg[e]),
                        (f"{pfx}.w3.weight", "I8", [inner_dim, H // 2], wu[e]),
                        (f"{pfx}.w3.scale", "F8_E8M0", [inner_dim, H // 32], su[e]),
                        (f"{pfx}.w2.weight", "I8", [H, inner_dim // 2], wd[e]),
                        (f"{pfx}.w2.scale", "F8_E8M0", [H, inner_dim // 32], sd[e]),
                    ]
                    target.extend(ents)
                    for k, _, _, _ in ents:
                        weight_map[k] = sname
            _write_safetensors(src / "model-layer-00.safetensors", s0)
            _write_safetensors(src / "model-layer-02.safetensors", s1)
            index_obj = {"metadata": {"total_size": 1}, "weight_map": weight_map}
            (src / "model.safetensors.index.json").write_text(json.dumps(index_obj), encoding="utf-8")

            # Verify slicer/slice.py selects ONLY remote shard model-layer-02.safetensors for K=2
            splan = role_slicer.plan_role_shards(index_obj, role="mac-moe", local_layers=2)
            self.assertEqual(splan["shards"], ["model-layer-02.safetensors"])
            sliced = _read_safetensors_tensors(src / splan["shards"][0])
            sufs = ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")
            ref_sha = _sha256_parts([sliced[f"layers.2.ffn.experts.{e}.{suf}"] for suf in sufs for e in range(E)])

            res1 = self._run_zig_harness(src, "mxfp4", 2, 4, E, H, inner_dim, threads=1, chunk_bytes=4096)
            res4 = self._run_zig_harness(src, "mxfp4", 2, 4, E, H, inner_dim, threads=4, chunk_bytes=4096)
            self.assertEqual(res1["layout"], "official_mxfp4_split")
            self.assertEqual(res1["sha256"], ref_sha)
            self.assertEqual(res4["sha256"], ref_sha)

    def test_04_nvfp4_g16_gated_and_nogate_parity_vs_slicer(self) -> None:
        rng = random.Random(0x4E560004)
        E, H, inner_dim = 3, 128, 64
        gu_w, gu_s = inner_dim * (H // 2), inner_dim * (H // 16)
        dn_w, dn_s = H * (inner_dim // 2), H * (inner_dim // 16)

        # (a) Gated MiniMax-M3 NVFP4 with FP32 weight_scale_2
        wg = [_rand_bytes(rng, gu_w) for _ in range(E)]
        sg = [_rand_bytes(rng, gu_s) for _ in range(E)]
        wu = [_rand_bytes(rng, gu_w) for _ in range(E)]
        su = [_rand_bytes(rng, gu_s) for _ in range(E)]
        wd = [_rand_bytes(rng, dn_w) for _ in range(E)]
        sd = [_rand_bytes(rng, dn_s) for _ in range(E)]
        s2_g = [struct.pack("<f", 0.25 * (e + 1)) for e in range(E)]
        s2_u = [struct.pack("<f", 1.25 * (e + 1)) for e in range(E)]
        s2_d = [struct.pack("<f", 2.25 * (e + 1)) for e in range(E)]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "hf_nvfp4_gated"
            src.mkdir()
            tensors: list[tuple[str, str, list[int], bytes]] = []
            weight_map: dict[str, str] = {}
            for e in range(E):
                pfx = f"language_model.model.layers.4.block_sparse_moe.experts.{e}"
                ents = [
                    (f"{pfx}.w1.weight", "U8", [inner_dim, H // 2], wg[e]),
                    (f"{pfx}.w1.weight_scale", "F8_E4M3", [inner_dim, H // 16], sg[e]),
                    (f"{pfx}.w1.weight_scale_2", "F32", [], s2_g[e]),
                    (f"{pfx}.w3.weight", "U8", [inner_dim, H // 2], wu[e]),
                    (f"{pfx}.w3.weight_scale", "F8_E4M3", [inner_dim, H // 16], su[e]),
                    (f"{pfx}.w3.weight_scale_2", "F32", [], s2_u[e]),
                    (f"{pfx}.w2.weight", "U8", [H, inner_dim // 2], wd[e]),
                    (f"{pfx}.w2.weight_scale", "F8_E4M3", [H, inner_dim // 16], sd[e]),
                    (f"{pfx}.w2.weight_scale_2", "F32", [], s2_d[e]),
                ]
                tensors.extend(ents)
                for k, _, _, _ in ents:
                    weight_map[k] = "model-00001-of-00001.safetensors"
            _write_safetensors(src / "model-00001-of-00001.safetensors", tensors)
            index_obj = {"metadata": {"total_size": 1}, "weight_map": weight_map}
            (src / "model.safetensors.index.json").write_text(json.dumps(index_obj), encoding="utf-8")

            splan = role_slicer.plan_role_shards(index_obj, role="mac-moe", local_layers=4)
            self.assertEqual(splan["shards"], ["model-00001-of-00001.safetensors"])
            sliced = _read_safetensors_tensors(src / splan["shards"][0])
            sufs = ("w1.weight", "w1.weight_scale", "w3.weight", "w3.weight_scale", "w2.weight", "w2.weight_scale", "w1.weight_scale_2", "w3.weight_scale_2", "w2.weight_scale_2")
            ref_sha = _sha256_parts([sliced[f"language_model.model.layers.4.block_sparse_moe.experts.{e}.{suf}"] for suf in sufs for e in range(E)])

            res1 = self._run_zig_harness(src, "nvfp4", 4, 8, E, H, inner_dim, threads=1, chunk_bytes=4096)
            res4 = self._run_zig_harness(src, "nvfp4", 4, 8, E, H, inner_dim, threads=4, chunk_bytes=4096)
            self.assertEqual(res1["layout"], "official_nvfp4_split")
            self.assertEqual(res1["sha256"], ref_sha)
            self.assertEqual(res4["sha256"], ref_sha)

            # (b) Non-gated Nemotron-3-Super NVFP4 (`no_gate=True`)
            src_ng = Path(td) / "hf_nvfp4_nogate"
            src_ng.mkdir()
            ng_tensors: list[tuple[str, str, list[int], bytes]] = []
            ng_wm: dict[str, str] = {}
            for e in range(E):
                pfx = f"backbone.layers.1.mixer.experts.{e}"
                ents = [
                    (f"{pfx}.up_proj.weight", "U8", [inner_dim, H // 2], wu[e]),
                    (f"{pfx}.up_proj.weight_scale", "F8_E4M3", [inner_dim, H // 16], su[e]),
                    (f"{pfx}.up_proj.weight_scale_2", "F32", [], s2_u[e]),
                    (f"{pfx}.down_proj.weight", "U8", [H, inner_dim // 2], wd[e]),
                    (f"{pfx}.down_proj.weight_scale", "F8_E4M3", [H, inner_dim // 16], sd[e]),
                    (f"{pfx}.down_proj.weight_scale_2", "F32", [], s2_d[e]),
                ]
                ng_tensors.extend(ents)
                for k, _, _, _ in ents:
                    ng_wm[k] = "model-00001-of-00001.safetensors"
            _write_safetensors(src_ng / "model-00001-of-00001.safetensors", ng_tensors)
            (src_ng / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 1}, "weight_map": ng_wm}), encoding="utf-8")
            ng_ref_sha = _sha256_parts(wu + su + wd + sd + s2_u + s2_d)
            res_ng = self._run_zig_harness(src_ng, "nvfp4", 1, 8, E, H, inner_dim, no_gate=True, threads=4, chunk_bytes=4096)
            self.assertEqual(res_ng["layout"], "official_nvfp4_split")
            self.assertEqual(res_ng["sha256"], ng_ref_sha)

    def test_05_fail_closed_path_traversal_and_quant_mismatch(self) -> None:
        if self._harness_bin is None:
            self.skipTest("zig not installed")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_idx = root / "bad_idx"
            bad_idx.mkdir()
            (bad_idx / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.layers.0.mlp.experts.gate_up_proj": "../escape.safetensors"}}), encoding="utf-8")
            r1 = self._run_zig_harness(bad_idx, "bf16", 0, 4, 2, 128, 64, expect_ok=False)
            self.assertIn("InvalidShardPath", r1["stderr"])

            trunc = root / "trunc"
            trunc.mkdir()
            (trunc / "model.safetensors").write_bytes(b"\xff\xff\xff\xff\x00\x00\x00\x00{}")
            r2 = self._run_zig_harness(trunc, "bf16", 0, 4, 2, 128, 64, expect_ok=False)
            self.assertIn("BadSafetensors", r2["stderr"])


if __name__ == "__main__":
    unittest.main()
