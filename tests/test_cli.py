#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Public unit test suite for HybridAFD v0.1 Zero-SSH CLI, index-driven shard
downloader, preset round-trip validation, live TCP handshake, BF16 wire defaults,
security guards, catalog schema, and `./hybridafd monitor`."""
from __future__ import annotations

import json
import os
import shlex
import socket
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from cli.catalog import Catalog, REPO_ROOT
from cli.download_cmd import (
    resolve_role_shards_from_index,
    run_download_cmd,
    write_filtered_index,
)
from cli.errors import HybridAFDError
from cli.main import build_parser, help_json_payload, main as cli_main
from cli.plan_cmd import PROVEN_PRESETS, _active_presets, run_plan_cmd
from cli.serve_cmd import (
    AFD_PROTO_VERSION,
    AFD_WIRE_MAGIC,
    AFD_OP_HELLO,
    AFD_OP_MODEL_INFO,
    AFD_OP_PING,
    HDR_FMT,
    HDR_SIZE,
    HELLO_RESP_FMT,
    MODEL_INFO_FMT,
    probe_worker_tcp,
    run_serve_cmd,
)
from cli.monitor_cmd import run_monitor_cmd
from cli.ports import DEFAULT_API_PORT, DEFAULT_STATS_PORT, default_stats_port
from cli.worker_cmd import run_worker_cmd


def _stamp_fake_dsv41_rev(root: Path) -> None:
    dsv41 = Catalog.load().get_model("deepseek-v41-flash")
    rev = dsv41.get("upstream_revision")
    if rev:
        (root / ".hybridafd_revision.json").write_text(
            json.dumps({"model": "deepseek-v41-flash", "upstream_revision": rev}),
            encoding="utf-8",
        )


def _make_fake_weights(root: Path, *, shards: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "num_hidden_layers": 40}), encoding="utf-8")
    _stamp_fake_dsv41_rev(root)
    for i in range(1, shards + 1):
        (root / f"model-{i:05d}-of-{shards:05d}.safetensors").write_bytes(b"0" * 64)
    return root


def _make_fake_dsv41_gpu_weights(root: Path, *, local_layers: int = 20) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "num_hidden_layers": 40}), encoding="utf-8")
    _stamp_fake_dsv41_rev(root)
    (root / "model-top.safetensors").write_bytes(b"0" * 64)
    for layer_idx in range(local_layers):
        (root / f"model-layer-{layer_idx:02d}.safetensors").write_bytes(b"0" * 64)
    (root / "model-upper-nonrouted.safetensors").write_bytes(b"0" * 64)
    (root / "engram-token-map.bin").write_bytes(b"0" * 16)
    (root / "engram-l1-r0of1.bin").write_bytes(b"0" * 16)
    (root / "engram-l14-r0of1.bin").write_bytes(b"0" * 16)
    return root


def _make_realistic_index(family: str) -> dict:
    """Build realistic model-000NN-of-000MM.safetensors index fixtures for all 4 launch families."""
    wmap: dict[str, str] = {}
    if family == "deepseek-v41-flash":
        total = 48
        wmap["model.embed_tokens.weight"] = f"model-00001-of-{total:05d}.safetensors"
        wmap["lm_head.weight"] = f"model-00048-of-{total:05d}.safetensors"
        for layer_idx in range(40):
            s_attn = f"model-{layer_idx + 2:05d}-of-{total:05d}.safetensors"
            wmap[f"model.layers.{layer_idx}.self_attn.wq_a.weight"] = s_attn
            wmap[f"model.layers.{layer_idx}.mlp.shared_experts.w1.weight"] = s_attn
            s_exp = f"model-{layer_idx + 8:05d}-of-{total:05d}.safetensors" if layer_idx >= 20 else s_attn
            wmap[f"model.layers.{layer_idx}.mlp.experts.0.gate_proj.weight"] = s_exp
            wmap[f"model.layers.{layer_idx}.mlp.experts.383.down_proj.weight"] = s_exp
        return {"metadata": {"total_size": int(475.0 * (1024 ** 3))}, "weight_map": wmap}

    if family == "minimax-m3-nvfp4":
        total = 88
        wmap["model.embed_tokens.weight"] = f"model-00001-of-{total:05d}.safetensors"
        wmap["lm_head.weight"] = f"model-00088-of-{total:05d}.safetensors"
        for layer_idx in range(60):
            s_attn = f"model-{min(layer_idx + 2, 20):05d}-of-{total:05d}.safetensors"
            wmap[f"model.layers.{layer_idx}.self_attn.q_proj.weight"] = s_attn
            if layer_idx >= 3:
                wmap[f"model.layers.{layer_idx}.block_sparse_moe.gate.weight"] = s_attn
                s_exp = f"model-{21 + layer_idx:05d}-of-{total:05d}.safetensors"
                wmap[f"model.layers.{layer_idx}.block_sparse_moe.experts.0.w1.weight"] = s_exp
                wmap[f"model.layers.{layer_idx}.block_sparse_moe.experts.127.w2.weight"] = s_exp
        return {"metadata": {"total_size": int(232.9 * (1024 ** 3))}, "weight_map": wmap}

    if family == "nemotron-3-super-120b-nvfp4":
        total = 17
        wmap["backbone.embeddings.weight"] = f"model-00001-of-{total:05d}.safetensors"
        wmap["lm_head.weight"] = f"model-00017-of-{total:05d}.safetensors"
        pat = "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME"
        for layer_idx, ch in enumerate(pat):
            if ch == "E":
                # Spread MoE layers cleanly across shards 2..16
                shard_idx = 2 + (layer_idx * 15) // 88
                s_exp = f"model-{shard_idx:05d}-of-{total:05d}.safetensors"
                wmap[f"backbone.layers.{layer_idx}.mixer.gate.weight"] = f"model-00001-of-{total:05d}.safetensors"
                wmap[f"backbone.layers.{layer_idx}.mixer.shared_experts.up_proj.weight"] = f"model-00001-of-{total:05d}.safetensors"
                wmap[f"backbone.layers.{layer_idx}.mixer.experts.0.up_proj.weight"] = s_exp
                wmap[f"backbone.layers.{layer_idx}.mixer.experts.511.down_proj.weight"] = s_exp
            else:
                wmap[f"backbone.layers.{layer_idx}.mixer.in_proj.weight"] = f"model-00001-of-{total:05d}.safetensors"
        return {"metadata": {"total_size": int(75.0 * (1024 ** 3))}, "weight_map": wmap}

    if family == "qwen35-122b-q8":
        total = 26
        wmap["language_model.model.embed_tokens.weight"] = f"model-00001-of-{total:05d}.safetensors"
        wmap["language_model.lm_head.weight"] = f"model-00026-of-{total:05d}.safetensors"
        for layer_idx in range(48):
            shard_idx = 1 + (layer_idx * 24) // 48
            s_layer = f"model-{shard_idx:05d}-of-{total:05d}.safetensors"
            wmap[f"language_model.model.layers.{layer_idx}.self_attn.q_proj.weight"] = f"model-00001-of-{total:05d}.safetensors"
            wmap[f"language_model.model.layers.{layer_idx}.mlp.shared_expert.gate_proj.weight"] = f"model-00001-of-{total:05d}.safetensors"
            wmap[f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight"] = s_layer
            wmap[f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.down_proj.weight"] = s_layer
        return {"metadata": {"total_size": int(121.7 * (1024 ** 3))}, "weight_map": wmap}

    raise ValueError(family)


class _MockAfdWorkerServer:
    """Loopback TCP server speaking AFD_OP_HELLO, AFD_OP_MODEL_INFO, and AFD_OP_PING."""

    def __init__(self, *, magic: int, expected_token: str, total_layers: int = 60, delay_s: float = 0.0) -> None:
        self.magic = magic
        self.expected_token = expected_token
        self.total_layers = total_layers
        self.delay_s = delay_s
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _recv_exact(self, conn: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            c = conn.recv(n - len(buf))
            if not c:
                raise EOFError
            buf.extend(c)
        return bytes(buf)

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                continue
            with conn:
                conn.settimeout(2.0)
                authed = False
                while not self._stop.is_set():
                    try:
                        raw = self._recv_exact(conn, HDR_SIZE)
                    except (OSError, EOFError):
                        break
                    magic, op, _flags, seq, plen = struct.unpack(HDR_FMT, raw)
                    payload = self._recv_exact(conn, plen) if plen else b""
                    if magic != self.magic:
                        break
                    if op == AFD_OP_HELLO:
                        tok = payload.decode("utf-8", errors="ignore")
                        ok = (tok == self.expected_token)
                        authed = ok
                        body = struct.pack(HELLO_RESP_FMT, 0 if ok else 1, AFD_PROTO_VERSION)
                        conn.sendall(struct.pack(HDR_FMT, self.magic, AFD_OP_HELLO, 0, seq, len(body)) + body)
                        if not ok:
                            break
                    elif op == AFD_OP_MODEL_INFO and authed:
                        body = struct.pack(MODEL_INFO_FMT, 4096, 2048, 256, 8, self.total_layers, 0, 0x1F, AFD_PROTO_VERSION)
                        conn.sendall(struct.pack(HDR_FMT, self.magic, AFD_OP_MODEL_INFO, 0, seq, len(body)) + body)
                    elif op == AFD_OP_PING and authed:
                        if self.delay_s > 0:
                            import time
                            time.sleep(self.delay_s)
                        conn.sendall(struct.pack(HDR_FMT, self.magic, AFD_OP_PING, 0, seq, 0))
                    else:
                        break


class TestHybridAFDCLI(unittest.TestCase):
    def _active_slugs(self) -> set[str]:
        return {m["slug"] for m in Catalog.load().public_models(include_lab=False)}

    def test_help_json_zero_ssh_and_active_catalog_models(self) -> None:
        cat = Catalog.load()
        expected_slugs = {m["slug"] for m in cat.public_models(include_lab=False)}
        payload = help_json_payload(cat)
        expected_ver = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(payload["version"], expected_ver)
        self.assertEqual(payload["schema"], "hybridafd.cli.v1")
        self.assertEqual(payload["wire_default"], "bf16")
        self.assertEqual(payload["transport"], "tcp")
        self.assertFalse(payload["ssh_probing"])
        subs = [s["name"] for s in payload["subcommands"]]
        self.assertEqual(subs, ["plan", "download", "worker", "serve", "tune", "monitor"])
        slugs = {m["slug"] for m in payload["models"]}
        self.assertEqual(slugs, expected_slugs)
        self.assertIn("deepseek-v41-flash", slugs)
        self.assertEqual(len(payload["models"]), len(expected_slugs))
        # Verify error codes have unique exit codes (no collision on 17/18)
        codes = payload["error_codes"]
        exit_codes = [c["exit_code"] for c in codes]
        self.assertEqual(len(exit_codes), len(set(exit_codes)), f"duplicate exit codes in error_codes: {codes}")

    def test_plan_offline_presets_and_measured_vs_estimated_vs_unmeasured(self) -> None:
        # The historical export contains only the TP=1 preset.
        single = set(PROVEN_PRESETS) == {"1x-rtx5090-512g-dsv41"}
        preset = "1x-rtx5090-512g-dsv41" if single else "2x-rtx6000-2mac-tb5-dsv41"
        data = json.loads((REPO_ROOT / PROVEN_PRESETS[preset].receipt).read_text(encoding="utf-8"))
        res = run_plan_cmd(SimpleNamespace(preset=preset, list_presets=False))
        self.assertTrue(res["ok"])
        self.assertEqual(res["selected"]["split"]["local_layers"], 0 if single else 22)
        self.assertEqual(res["selected"]["performance"]["source"], "measured")
        self.assertEqual(res["selected"]["performance"]["tok_s"], round(data["metrics"]["c1"]["pooled_tok_s"], 1))
        self.assertEqual(res["selected"]["wire_format"], "bf16")

        # Unmeasured context/slots exceeding receipt envelope -> estimated (NEVER "measured"!)
        res_est = run_plan_cmd(
            SimpleNamespace(
                preset=preset,
                list_presets=False,
                context=196608,
                slots=16,
            )
        )
        self.assertTrue(res_est["ok"])
        self.assertEqual(res_est["selected"]["performance"]["source"], "estimated")
        self.assertIsNone(res_est["selected"]["performance"]["tok_s"])
        self.assertIn("estimated", res_est["selected"]["performance"]["label"])

        # Custom hardware without exact receipt -> unmeasured (no fabricated tok/s!)
        res2 = run_plan_cmd(
            SimpleNamespace(
                preset=None,
                list_presets=False,
                vram=128,
                gpus=2,
                mac_ram=512,
                gpu_arch="sm_120",
                model="deepseek-v41-flash",
            )
        )
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["selected"]["performance"]["source"], "unmeasured")
        self.assertIsNone(res2["selected"]["performance"]["tok_s"])
        self.assertIn("unmeasured", res2["selected"]["performance"]["label"])

        # DeepSeek-V4.1-Flash honestly reports 188.8 GiB Engram host RAM requirement (256 GB recommended)
        res3 = run_plan_cmd(
            SimpleNamespace(
                preset=None,
                list_presets=False,
                vram=192,
                gpus=2,
                mac_ram=512,
                gpu_arch="sm_120",
                model="deepseek-v41-flash",
            )
        )
        self.assertTrue(res3["ok"])
        self.assertAlmostEqual(res3["selected"]["split"]["engram_host_ram_gib"], 188.8, places=1)
        self.assertIn("256 GB", res3["selected"]["split"]["engram_note"])
        self.assertIn("gpu_prepare", res3["selected"]["commands"])
        self.assertIn("prepare_dsv41_gpu.py", res3["selected"]["commands"]["gpu_prepare"])

        if "minimax-m3-nvfp4" in self._active_slugs():
            res_mm = run_plan_cmd(SimpleNamespace(preset="1x-rtx6000-256g-minimax-m3", list_presets=False))
            self.assertTrue(res_mm["ok"])
            self.assertEqual(res_mm["selected"]["split"]["local_layers"], 17)
            self.assertEqual(res_mm["selected"]["performance"]["source"], "measured")
            self.assertEqual(res_mm["selected"]["performance"]["tok_s"], 55.8)

    def test_download_index_driven_all_4_launch_models_and_zero_shard_hard_fail(self) -> None:
        cat = Catalog.load()
        cases = [
            ("deepseek-v41-flash", 20),
            ("minimax-m3-nvfp4", 18),
            ("nemotron-3-super-120b-nvfp4", 65),
            ("qwen35-122b-q8", 40),
        ]
        active_slugs = {m["slug"] for m in cat.models}
        for slug, k in cases:
            if slug not in active_slugs:
                continue
            model = cat.get_model(slug)
            idx = _make_realistic_index(slug)
            for role in ("mac", "gpu"):
                plan = resolve_role_shards_from_index(model, role, k, idx)
                self.assertGreater(len(plan["shards"]), 0, f"{slug} role={role} matched 0 shards")
                self.assertTrue(
                    all(s.startswith("model-") and s.endswith(".safetensors") for s in plan["shards"]),
                    f"{slug} role={role} did not resolve exact model-*.safetensors names: {plan['shards'][:3]}",
                )
                for req_meta in ("config.json", "tokenizer*", "generation_config.json", "chat_template*", "hf_quant_config.json", "model.safetensors.index.json"):
                    self.assertIn(req_meta, plan["include"])
                # Must never emit broken *layer* globs
                self.assertFalse(any("*layer*" in inc for inc in plan["include"]))

                # Also verify dry-run with --index file on disk
                with tempfile.TemporaryDirectory() as td:
                    idx_file = Path(td) / "model.safetensors.index.json"
                    idx_file.write_text(json.dumps(idx), encoding="utf-8")
                    res = run_download_cmd(
                        SimpleNamespace(
                            model=slug,
                            role=role,
                            local_layers=k,
                            dir=str(Path(td) / "out"),
                            index=str(idx_file),
                            weights=None,
                            dry_run=True,
                        ),
                        catalog=cat,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["plan"]["selected_shard_count"], len(plan["shards"]))
                    for sh in plan["shards"]:
                        self.assertIn(sh, res["command"])

        # Out-of-bounds K is rejected with ERR_INVALID_ARGS (always verify DS41; also MiniMax when present)
        with self.assertRaises(HybridAFDError) as ctx_oob_ds:
            resolve_role_shards_from_index(
                cat.get_model("deepseek-v41-flash"),
                "mac",
                40,  # K == num_moe_layers -> outside [0, 39]
                _make_realistic_index("deepseek-v41-flash"),
            )
        self.assertEqual(ctx_oob_ds.exception.code, "ERR_INVALID_ARGS")

        if "minimax-m3-nvfp4" in active_slugs:
            with self.assertRaises(HybridAFDError) as ctx_oob:
                resolve_role_shards_from_index(
                    cat.get_model("minimax-m3-nvfp4"),
                    "mac",
                    60,  # K == layers -> outside [0, 59]
                    _make_realistic_index("minimax-m3-nvfp4"),
                )
            self.assertEqual(ctx_oob.exception.code, "ERR_INVALID_ARGS")

            # Hard error (ERR_WEIGHTS_MISMATCH) when 0 weight shards match for an in-bounds K
            partial_idx = {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00088.safetensors",
                    "model.layers.3.block_sparse_moe.experts.0.w1.weight": "model-00024-of-00088.safetensors",
                }
            }
            with self.assertRaises(HybridAFDError) as ctx:
                resolve_role_shards_from_index(
                    cat.get_model("minimax-m3-nvfp4"),
                    "mac",
                    59,  # in-bounds, but no layer-59 experts in index -> 0 remote shards
                    partial_idx,
                )
            self.assertEqual(ctx.exception.code, "ERR_WEIGHTS_MISMATCH")

        # Hard error on empty weight_map
        with self.assertRaises(HybridAFDError) as ctx2:
            resolve_role_shards_from_index(
                cat.get_model("deepseek-v41-flash"),
                "gpu",
                20,
                {"weight_map": {}},
            )
        self.assertEqual(ctx2.exception.code, "ERR_WEIGHTS_MISMATCH")

        # Hard error if hf download exits 0 but writes 0 .safetensors files on disk
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "empty_dl"
            idx_file = Path(td) / "idx.json"
            idx_file.write_text(json.dumps(_make_realistic_index("deepseek-v41-flash")), encoding="utf-8")
            with self.assertRaises(HybridAFDError) as ctx3:
                run_download_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        role="mac",
                        local_layers=20,
                        dir=str(out_dir),
                        index=str(idx_file),
                        weights=None,
                        dry_run=False,
                    ),
                    catalog=cat,
                    run_fn=lambda cmd, check=False: SimpleNamespace(returncode=0),
                )
            self.assertEqual(ctx3.exception.code, "ERR_WEIGHTS_MISMATCH")

    def test_download_offline_weights_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_weights(Path(td) / "dsv41-mac")
            val = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="mac",
                    local_layers=20,
                    dir=None,
                    index=None,
                    weights=str(wdir),
                    dry_run=False,
                )
            )
            self.assertTrue(val["ok"])
            self.assertEqual(val["mode"], "offline_validate")
            self.assertEqual(val["shard_count"], 2)

    def test_worker_token_via_env_not_argv_and_no_ssh_serve_oneliner(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_weights(Path(td) / "dsv41-mac")
            fake_bin = Path(td) / "hybridafd-mac-worker"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            res = run_worker_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(wdir),
                    local_layers=20,
                    bind="198.51.100.10",
                    port=29950,
                    token=None,
                    allow_peer="198.51.100.20",
                    unsafe_no_auth=False,
                    tuning=None,
                    binary=str(fake_bin),
                    strict=False,
                    dry_run=True,
                ),
                mac_probe_fn=lambda: {
                    "os": "Darwin",
                    "arch": "arm64",
                    "ram_gib": 512.0,
                    "wired_limit_mb": 0,
                    "swap_used_mb": 0.0,
                    "chip_slug": "apple_m5_ultra",
                },
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["token_generated"])
            self.assertEqual(res["transport"], "tcp")
            self.assertEqual(res["wire_format"], "bf16")
            # Token must NOT be in child argv (ps-visible), only via HYBRIDAFD_TOKEN env!
            self.assertNotIn("--token", res["command"])
            self.assertIn("HYBRIDAFD_TOKEN=", res["gpu_serve_command"])
            self.assertNotIn("ssh ", res["gpu_serve_command"])

    def test_serve_live_tcp_handshake_auth_env_and_strict(self) -> None:
        srv = _MockAfdWorkerServer(magic=AFD_WIRE_MAGIC, expected_token="secret-tok-123", total_layers=40)
        srv.start()
        try:
            # 1. Successful AFD_OP_HELLO + AFD_OP_MODEL_INFO + AFD_OP_PING
            probe = probe_worker_tcp("127.0.0.1", srv.port, magic=AFD_WIRE_MAGIC, token="secret-tok-123")
            self.assertTrue(probe["reachable"])
            self.assertEqual(probe["wire_version"], AFD_PROTO_VERSION)
            self.assertEqual(probe["model_info"]["total_layers"], 40)

            # 2. Wrong token rejected cleanly
            with self.assertRaises(HybridAFDError) as ctx:
                probe_worker_tcp("127.0.0.1", srv.port, magic=AFD_WIRE_MAGIC, token="wrong-token")
            self.assertEqual(ctx.exception.code, "ERR_WORKER_UNREACHABLE")

            with tempfile.TemporaryDirectory() as td:
                wdir = _make_fake_dsv41_gpu_weights(Path(td) / "dsv41-gpu", local_layers=20)
                fake_bin = Path(td) / "hybridafd-dsv41-server"
                fake_bin.write_bytes(b"#!/bin/sh\n")

                # 3. Non-loopback bind without API key hard-fails!
                with self.assertRaises(HybridAFDError) as ctx2:
                    run_serve_cmd(
                        SimpleNamespace(
                            model="deepseek-v41-flash",
                            weights=str(wdir),
                            local_layers=20,
                            rank1_local_layers=None,
                            gpus=2,
                            worker=f"127.0.0.1:{srv.port}",
                            token="secret-tok-123",
                            host="0.0.0.0",
                            port=8090,
                            api_key=None,
                            unsafe_no_auth=False,
                            wire_fp8=False,
                            binary=str(fake_bin),
                            skip_worker_probe=True,
                            strict=False,
                            dry_run=True,
                        ),
                        gpu_probe_fn=lambda: {
                            "driver_ok": True,
                            "gpus": 2,
                            "total_vram_gib": 192.0,
                            "arch": "sm_120",
                            "names": ["RTX PRO 6000", "RTX PRO 6000"],
                            "link_gbps": 10.0,
                        },
                    )
                self.assertEqual(ctx2.exception.code, "ERR_AUTH_REQUIRED")

                # 4. Non-loopback with --unsafe-no-auth sets HYBRIDAFD_ALLOW_UNAUTHENTICATED_LAN=1
                res_unsafe = run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        rank1_local_layers=None,
                        gpus=2,
                        worker=f"127.0.0.1:{srv.port}",
                        token="secret-tok-123",
                        host="0.0.0.0",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=True,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 192.0,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000", "RTX PRO 6000"],
                        "link_gbps": 10.0,
                    },
                )
                self.assertEqual(res_unsafe["env"]["HYBRIDAFD_ALLOW_UNAUTHENTICATED_LAN"], "1")

                # 5. API key passed via HYBRIDAFD_API_KEY env, NOT --api-key in child argv
                res = run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        rank1_local_layers=None,
                        gpus=2,
                        worker=f"127.0.0.1:{srv.port}",
                        token="secret-tok-123",
                        host="0.0.0.0",
                        port=8090,
                        api_key="my-secret-api-key",
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=False,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 192.0,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000", "RTX PRO 6000"],
                        "link_gbps": 10.0,
                    },
                )
                self.assertTrue(res["ok"])
                self.assertNotIn("--api-key", res["command"])
                self.assertEqual(res["env"]["HYBRIDAFD_API_KEY"], "<redacted>")
                self.assertEqual(res["env"]["HYBRIDAFD_WIRE_FP8"], "0")
                self.assertEqual(res["env"]["AFD_FP8_WIRE"], "0")
                self.assertEqual(res["env"]["AFD_PEER_HOST"], "127.0.0.1")
                self.assertEqual(res["env"]["AFD_PEER_PORT"], str(srv.port))
                self.assertEqual(res["env"]["AFD_LOCAL_LAYERS"], "20")

                # 6. <10GbE link speed under --strict escalates warning to ERR_STRICT_WARNING
                with self.assertRaises(HybridAFDError) as ctx3:
                    run_serve_cmd(
                        SimpleNamespace(
                            model="deepseek-v41-flash",
                            weights=str(wdir),
                            local_layers=20,
                            rank1_local_layers=None,
                            gpus=2,
                            worker=f"127.0.0.1:{srv.port}",
                            token="secret-tok-123",
                            host="127.0.0.1",
                            port=8090,
                            api_key=None,
                            unsafe_no_auth=False,
                            binary=str(fake_bin),
                            skip_worker_probe=False,
                            strict=True,
                            dry_run=True,
                        ),
                        gpu_probe_fn=lambda: {
                            "driver_ok": True,
                            "gpus": 2,
                            "total_vram_gib": 192.0,
                            "arch": "sm_120",
                            "names": ["RTX PRO 6000", "RTX PRO 6000"],
                            "link_gbps": 2.5,
                        },
                    )
                self.assertEqual(ctx3.exception.code, "ERR_STRICT_WARNING")
        finally:
            srv.stop()

    def test_monitor_replay_and_serve_default_ports(self) -> None:
        single = set(PROVEN_PRESETS) == {"1x-rtx5090-512g-dsv41"}
        receipt = REPO_ROOT / "benchmarks" / "receipts" / (
            "sim5090_deepseek_v41_flash_tp1.json" if single else "workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json"
        )
        rows = json.loads(receipt.read_text(encoding="utf-8"))["metrics"]["concurrency"]
        res = run_monitor_cmd(
            SimpleNamespace(
                replay=str(receipt),
                render_svg=None,
                json=True,
                once=True,
                window=3,
                width=96,
                color="none",
            )
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "replay")
        self.assertEqual(res["tok_s"], max(row["agg_tok_s"] for row in rows))

        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_dsv41_gpu_weights(Path(td) / "dsv41", local_layers=20)
            fake_bin = Path(td) / "hybridafd-dsv41-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            old_sp = os.environ.pop("AFD_STATS_PORT", None)
            try:
                s_default = run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        gpus=2,
                        worker="192.0.2.20:29950",
                        host="127.0.0.1",
                        port=DEFAULT_API_PORT,
                        api_key=None,
                        unsafe_no_auth=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {"driver_ok": False},
                )
                self.assertEqual(s_default["listen"], f"http://127.0.0.1:{DEFAULT_API_PORT}")
                self.assertEqual(s_default["stats_port"], DEFAULT_STATS_PORT)
                self.assertEqual(s_default["env"]["AFD_STATS_PORT"], str(DEFAULT_STATS_PORT))

                # Custom --port auto-derives AFD_STATS_PORT = api_port + 1
                s_custom = run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        gpus=2,
                        worker="192.0.2.20:29950",
                        host="127.0.0.1",
                        port=29100,
                        api_key=None,
                        unsafe_no_auth=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {"driver_ok": False},
                )
                self.assertEqual(s_custom["stats_port"], default_stats_port(29100))
                self.assertEqual(s_custom["env"]["AFD_STATS_PORT"], "29101")

                # Explicit AFD_STATS_PORT env overrides api_port + 1
                os.environ["AFD_STATS_PORT"] = "29555"
                s_override = run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        gpus=2,
                        worker="192.0.2.20:29950",
                        host="127.0.0.1",
                        port=29100,
                        api_key=None,
                        unsafe_no_auth=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {"driver_ok": False},
                )
                self.assertEqual(s_override["stats_port"], 29555)
                self.assertEqual(s_override["env"]["AFD_STATS_PORT"], "29555")
            finally:
                if old_sp is not None:
                    os.environ["AFD_STATS_PORT"] = old_sp
                else:
                    os.environ.pop("AFD_STATS_PORT", None)

    def test_cli_main_entrypoint_plan_json(self) -> None:
        rc = cli_main(["plan", "--list-presets", "--json"])
        self.assertEqual(rc, 0)

    def test_all_presets_fit_match_receipts_and_roundtrip_worker_serve(self) -> None:
        """Round-trip test: EVERY preset emitted by plan_cmd must pass worker_cmd and serve_cmd
        validators cleanly with zero ERR_MAC_MEMORY_CAP or ERR_VRAM_CAP failures."""
        parser = build_parser()
        active_presets = _active_presets(Catalog.load())
        self.assertTrue(active_presets, "expected at least one active receipt-backed preset")
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_weights(Path(td) / "weights")
            dsv41_wdirs: dict[int, Path] = {}
            fake_bin = Path(td) / "bin_mock"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            for name, preset in active_presets.items():
                res = run_plan_cmd(SimpleNamespace(preset=name, list_presets=False))
                self.assertTrue(res["ok"], f"preset {name} failed")
                sel = res["selected"]
                self.assertTrue(sel["fits"], f"preset {name} does not fit: {sel.get('reason')}")
                self.assertEqual(sel["split"]["local_layers"], preset.local_layers)
                self.assertLessEqual(sel["split"]["gpu_total_gib"], sel["hardware"]["usable_vram_gib"] + 0.05)
                self.assertLessEqual(sel["split"]["mac_total_gib"], sel["hardware"]["mac_wired_cap_gib"] + 0.05)

                # Verify receipt exists & C=1 pooled tok/s matches
                rpath = REPO_ROOT / preset.receipt
                self.assertTrue(rpath.exists(), f"missing receipt for preset {name}: {preset.receipt}")
                rec = json.loads(rpath.read_text(encoding="utf-8"))
                c1 = rec.get("metrics", {}).get("c1", {}).get("pooled_tok_s")
                if c1 is not None:
                    self.assertAlmostEqual(
                        sel["performance"]["tok_s"],
                        round(float(c1), 1),
                        places=1,
                        msg=f"preset {name} tok/s mismatch vs receipt {preset.receipt}",
                    )

                # Parse emitted mac_worker command and run worker_cmd (non-dry-run validation!)
                worker_cmd_str = (
                    sel["commands"]["mac_worker"]
                    .replace("<RANK1_MAC_IP>", "198.51.100.21")
                )
                worker_tokens = shlex.split(worker_cmd_str)[1:]  # strip ./hybridafd
                w_args = parser.parse_args(worker_tokens)
                w_args.weights = str(wdir)
                w_args.binary = str(fake_bin)
                w_args.bind = "127.0.0.1"
                w_args.json = True
                if preset.mac_count == 2:
                    w_args.token = "a" * 32
                w_res = run_worker_cmd(
                    w_args,
                    mac_probe_fn=lambda ram=preset.mac_ram_gib: {
                        "os": "Darwin",
                        "arch": "arm64",
                        "ram_gib": ram,
                        "wired_limit_mb": 0,
                        "swap_used_mb": 0.0,
                        "chip_slug": "apple_m5_ultra",
                    },
                    run_fn=lambda argv, env=None, check=False: SimpleNamespace(returncode=0),
                )
                self.assertTrue(w_res["ok"], f"preset {name} worker_cmd failed")
                mem_checks = [c for c in w_res["checks"] if c["check"] == "mac_memory"]
                self.assertEqual(mem_checks[0]["status"], "PASS", f"preset {name} failed mac_memory check: {mem_checks}")
                if preset.rank1_local_layers:
                    self.assertIn(f"--rank1-local-layers {preset.rank1_local_layers}", w_res["gpu_serve_command"])
                    self.assertIn("--gpus 2", w_res["gpu_serve_command"])

                # Parse emitted gpu_serve command and run serve_cmd (non-dry-run validation!)
                serve_cmd_str = (
                    sel["commands"]["gpu_serve"]
                    .replace("<MAC_LAN_IP>", "127.0.0.1")
                    .replace("<RANK0_MAC_IP>", "127.0.0.1")
                    .replace("<RANK1_MAC_IP>", "127.0.0.1")
                )
                serve_tokens = shlex.split(serve_cmd_str)[1:]
                s_args = parser.parse_args(serve_tokens)
                if preset.model == "deepseek-v41-flash":
                    if preset.local_layers not in dsv41_wdirs:
                        dsv41_wdirs[preset.local_layers] = _make_fake_dsv41_gpu_weights(
                            Path(td) / f"dsv41_gpu_k{preset.local_layers}",
                            local_layers=preset.local_layers,
                        )
                    s_args.weights = str(dsv41_wdirs[preset.local_layers])
                elif preset.model == "ergo-1.1t-mxfp4":
                    ew = Path(td) / f"ergo_gpu_k{preset.local_layers}"
                    ew.mkdir(parents=True, exist_ok=True)
                    (ew / "config.json").write_text('{"model_type": "ergo"}\n', encoding="utf-8")
                    (ew / "model-top.safetensors").write_bytes(b"0" * 64)
                    (ew / "model-upper-nonrouted.safetensors").write_bytes(b"0" * 64)
                    for li in range(preset.local_layers):
                        (ew / f"model-layer-{li:02d}.safetensors").write_bytes(b"0" * 64)
                    s_args.weights = str(ew)
                else:
                    s_args.weights = str(wdir)
                s_args.binary = str(fake_bin)
                if getattr(s_args, "drafter", None):
                    dr_dir = Path(td) / "fake_drafter"
                    dr_dir.mkdir(parents=True, exist_ok=True)
                    (dr_dir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
                    (dr_dir / "model.safetensors").write_bytes(b"0" * 64)
                    s_args.drafter = str(dr_dir)
                s_args.skip_worker_probe = True
                s_args.json = True
                if preset.gpus == 2 and preset.model not in ("deepseek-v41-flash", "ergo-1.1t-mxfp4"):
                    s_args.dry_run = True  # verify 2-rank plan cleanly without spawning real subprocesses
                s_res = run_serve_cmd(
                    s_args,
                    gpu_probe_fn=lambda p=preset: {
                        "driver_ok": True,
                        "gpus": p.gpus,
                        "total_vram_gib": p.gpus * p.vram_per_gpu_gib,
                        "arch": p.gpu_arch,
                        "names": ["Blackwell"] * p.gpus,
                        "link_gbps": 10.0,
                    },
                    run_fn=lambda argv, env=None, check=False: SimpleNamespace(returncode=0),
                )
                self.assertTrue(s_res["ok"], f"preset {name} serve_cmd failed")
                vram_checks = [c for c in s_res["checks"] if c["check"] == "vram"]
                self.assertEqual(vram_checks[0]["status"], "PASS", f"preset {name} failed vram check: {vram_checks}")
                if preset.gpus == 2 and preset.model not in ("deepseek-v41-flash", "ergo-1.1t-mxfp4"):
                    self.assertTrue(s_res["multi_rank"])
                    self.assertIn("rank0_env", s_res)
                    self.assertIn("rank1_env", s_res)
                if preset.rank1_local_layers:
                    self.assertEqual(s_res["env"]["TF_AFD_LOCAL_LAYERS"], str(preset.local_layers))
                    self.assertEqual(s_res["env"]["TF_AFD_RANK1_LOCAL_LAYERS"], str(preset.rank1_local_layers))

    def test_rank1_local_layers_validation_and_asym_tp2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dsv41_wdir = _make_fake_dsv41_gpu_weights(Path(td) / "dsv41", local_layers=20)
            fake_bin = Path(td) / "hybridafd-dsv41-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            # DeepSeek-V4.1-Flash rejects --rank1-local-layers cleanly
            with self.assertRaises(HybridAFDError) as ctx_ds:
                run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(dsv41_wdir),
                        local_layers=20,
                        rank1_local_layers=24,
                        gpus=2,
                        worker="127.0.0.1:29950",
                        token="tok-ds",
                        host="127.0.0.1",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 192.0,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000", "RTX PRO 6000"],
                        "link_gbps": 10.0,
                    },
                )
            self.assertEqual(ctx_ds.exception.code, "ERR_INVALID_ARGS")

            if "nemotron-3-super-120b-nvfp4" in self._active_slugs():
                wdir = _make_fake_weights(Path(td) / "nemotron")
                res = run_serve_cmd(
                    SimpleNamespace(
                        model="nemotron-3-super-120b-nvfp4",
                        weights=str(wdir),
                        local_layers=40,
                        rank1_local_layers=65,
                        worker="127.0.0.1:29950",
                        token="tok-nemo",
                        host="127.0.0.1",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 64.0,
                        "arch": "sm_120",
                        "names": ["RTX 5090", "RTX 5090"],
                        "link_gbps": 10.0,
                    },
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["local_moe_layers"], 29)
                self.assertEqual(res["remote_moe_layers"], 11)
                self.assertNotIn("TF_AFD_NO_MTP", res["env"])
                self.assertEqual(res["env"]["TF_AFD_LOCAL_LAYERS"], "40")
                self.assertEqual(res["env"]["TF_AFD_RANK1_LOCAL_LAYERS"], "65")

                res_nodraft = run_serve_cmd(
                    SimpleNamespace(
                        model="nemotron-3-super-120b-nvfp4",
                        weights=str(wdir),
                        local_layers=40,
                        rank1_local_layers=65,
                        worker="127.0.0.1:29950",
                        token="tok-nemo",
                        host="127.0.0.1",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        no_drafts=True,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 64.0,
                        "arch": "sm_120",
                        "names": ["RTX 5090", "RTX 5090"],
                        "link_gbps": 10.0,
                    },
                )
                self.assertTrue(res_nodraft["ok"])
                self.assertEqual(res_nodraft["env"]["TF_AFD_NO_MTP"], "1")
                self.assertIn("--no-drafts", res_nodraft["command"])

    def test_deepseek_env_vars_and_layout_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_dir = _make_fake_weights(Path(td) / "dsv41_raw")
            prep_dir = _make_fake_dsv41_gpu_weights(Path(td) / "dsv41_prep", local_layers=20)
            fake_bin = Path(td) / "hybridafd-dsv41-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            # B1: Raw HF shards without prepare_dsv41_gpu.py + Engram pack MUST fail with actionable fix
            with self.assertRaises(HybridAFDError) as ctx:
                run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(raw_dir),
                        local_layers=20,
                        rank1_local_layers=None,
                        gpus=2,
                        worker="127.0.0.1:29950",
                        token="tok-ds",
                        host="127.0.0.1",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 192.0,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000", "RTX PRO 6000"],
                        "link_gbps": 10.0,
                    },
                )
            self.assertEqual(ctx.exception.code, "ERR_WEIGHTS_MISMATCH")
            self.assertIn("prepare_dsv41_gpu.py", ctx.exception.fix)
            self.assertIn("tf-dsv41-engram-pack", ctx.exception.fix)

            # Prepared DeepSeek GPU layout passes and sets AFD_* env vars
            res = run_serve_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(prep_dir),
                    local_layers=20,
                    rank1_local_layers=None,
                    gpus=2,
                    worker="127.0.0.1:29950",
                    token="tok-ds",
                    host="127.0.0.1",
                    port=8090,
                    api_key=None,
                    unsafe_no_auth=False,
                    wire_fp8=False,
                    binary=str(fake_bin),
                    skip_worker_probe=True,
                    strict=False,
                    dry_run=True,
                ),
                gpu_probe_fn=lambda: {
                    "driver_ok": True,
                    "gpus": 2,
                    "total_vram_gib": 192.0,
                    "arch": "sm_120",
                    "names": ["RTX PRO 6000", "RTX PRO 6000"],
                    "link_gbps": 10.0,
                },
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["env"]["AFD_PEER_HOST"], "127.0.0.1")
            self.assertEqual(res["env"]["AFD_PEER_PORT"], "29950")
            self.assertEqual(res["env"]["AFD_LOCAL_LAYERS"], "20")
            self.assertEqual(res["env"]["AFD_FP8_WIRE"], "0")

    def test_download_filtered_index_and_dsv41_prepare_commands(self) -> None:
        cat = Catalog.load()
        with tempfile.TemporaryDirectory() as td:
            # write_filtered_index strips skipped shards and preserves .full.json
            idx = _make_realistic_index("deepseek-v41-flash")
            plan = resolve_role_shards_from_index(cat.get_model("deepseek-v41-flash"), "gpu", 20, idx)
            self.assertLess(len(plan["shards"]), plan["total_shards"])

            out_dir = Path(td) / "ds_gpu"
            out_dir.mkdir()
            (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
            filt_info = write_filtered_index(out_dir, plan["shards"])
            self.assertTrue(filt_info["filtered"])
            self.assertTrue((out_dir / "model.safetensors.index.full.json").is_file())
            filtered_idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(set(filtered_idx["weight_map"].values()), set(plan["shards"]))
            self.assertLess(len(filtered_idx["weight_map"]), len(idx["weight_map"]))

            # deepseek-v41-flash --role gpu dry-run emits prepare_commands
            ds_idx_file = Path(td) / "ds_idx.json"
            ds_idx_file.write_text(json.dumps(idx), encoding="utf-8")
            res = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="gpu",
                    local_layers=20,
                    dir=str(Path(td) / "ds_raw"),
                    index=str(ds_idx_file),
                    weights=None,
                    dry_run=True,
                ),
                catalog=cat,
            )
            self.assertTrue(res["ok"])
            self.assertIn("prepare_commands", res)
            self.assertTrue(any("prepare_dsv41_gpu.py" in c for c in res["prepare_commands"]))
            self.assertTrue(any("tf-dsv41-engram-pack" in c for c in res["prepare_commands"]))

    def test_tp2_launch_and_worker_oneliner(self) -> None:
        active = self._active_slugs()
        with tempfile.TemporaryDirectory() as td:
            dsv41_dir = _make_fake_dsv41_gpu_weights(Path(td) / "ds_gpu", local_layers=20)
            wdir = _make_fake_weights(Path(td) / "weights")
            fake_bin = Path(td) / "hybridafd-dsv41-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            # DeepSeek-V4.1-Flash TP=2 (--gpus 2) serve + worker one-liner
            res_ds = run_serve_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(dsv41_dir),
                    local_layers=20,
                    rank1_local_layers=None,
                    gpus=2,
                    worker="127.0.0.1:29950",
                    token="tok-ds2",
                    host="127.0.0.1",
                    port=8090,
                    api_key=None,
                    unsafe_no_auth=False,
                    wire_fp8=False,
                    binary=str(fake_bin),
                    skip_worker_probe=True,
                    strict=False,
                    dry_run=True,
                ),
                gpu_probe_fn=lambda: {
                    "driver_ok": True,
                    "gpus": 2,
                    "total_vram_gib": 192.0,
                    "arch": "sm_120",
                    "names": ["RTX PRO 6000", "RTX PRO 6000"],
                    "link_gbps": 10.0,
                },
            )
            self.assertTrue(res_ds["ok"])
            self.assertEqual(res_ds["env"]["AFD_TP_SIZE"], "2")
            self.assertIn("--no-update-check", res_ds["command"])

            w_ds = run_worker_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(wdir),
                    local_layers=20,
                    rank1_local_layers=None,
                    gpus=2,
                    bind="198.51.100.10",
                    port=29950,
                    token="tok-ds2",
                    allow_peer=None,
                    unsafe_no_auth=False,
                    tuning=None,
                    binary=str(fake_bin),
                    strict=False,
                    dry_run=True,
                ),
                mac_probe_fn=lambda: {
                    "os": "Darwin",
                    "arch": "arm64",
                    "ram_gib": 512.0,
                    "wired_limit_mb": 0,
                    "swap_used_mb": 0.0,
                    "chip_slug": "apple_m5_ultra",
                },
            )
            self.assertTrue(w_ds["ok"])
            self.assertIn("--gpus 2", w_ds["gpu_serve_command"])

            if "minimax-m3-nvfp4" in active and "nemotron-3-super-120b-nvfp4" in active:
                res_mm = run_serve_cmd(
                    SimpleNamespace(
                        model="minimax-m3-nvfp4",
                        weights=str(wdir),
                        local_layers=12,
                        rank1_local_layers=None,
                        gpus=2,
                        worker="127.0.0.1:29951",
                        token="tok-mm2",
                        host="127.0.0.1",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 64.0,
                        "arch": "sm_120",
                        "names": ["RTX 5090", "RTX 5090"],
                        "link_gbps": 10.0,
                    },
                )
                self.assertTrue(res_mm["ok"])
                self.assertTrue(res_mm["multi_rank"])
                self.assertEqual(res_mm["rank0_env"]["TF_MINIMAX_RANK"], "0")
                self.assertEqual(res_mm["rank1_env"]["TF_MINIMAX_RANK"], "1")

                w_res = run_worker_cmd(
                    SimpleNamespace(
                        model="nemotron-3-super-120b-nvfp4",
                        weights=str(wdir),
                        local_layers=40,
                        rank1_local_layers=65,
                        gpus=2,
                        bind="198.51.100.10",
                        port=29951,
                        token="tok-ne2",
                        allow_peer=None,
                        unsafe_no_auth=False,
                        tuning=None,
                        binary=str(fake_bin),
                        strict=False,
                        dry_run=True,
                    ),
                    mac_probe_fn=lambda: {
                        "os": "Darwin",
                        "arch": "arm64",
                        "ram_gib": 48.0,
                        "wired_limit_mb": 0,
                        "swap_used_mb": 0.0,
                        "chip_slug": "apple_m4_pro",
                    },
                )
                self.assertTrue(w_res["ok"])
                self.assertEqual(w_res["remote_start_layer"], 65)
                self.assertIn("--rank1-local-layers 65", w_res["gpu_serve_command"])

    def test_serve_default_parser_port_is_28130(self) -> None:
        parser = build_parser()
        ns = parser.parse_args(["serve", "--model", "deepseek-v41-flash", "--weights", "/tmp/w", "--worker", "127.0.0.1:29950"])
        self.assertEqual(ns.port, DEFAULT_API_PORT)
        self.assertEqual(DEFAULT_API_PORT, 28130)
        self.assertEqual(DEFAULT_STATS_PORT, 28131)

    def test_serve_wsl2_soft_warn_only_on_real_wsl2(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_dsv41_gpu_weights(Path(td) / "dsv41", local_layers=20)
            fake_bin = Path(td) / "hybridafd-dsv41-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            prev = os.environ.get("WSL_DISTRO_NAME")
            prev_i = os.environ.get("WSL_INTEROP")
            os.environ.pop("WSL_DISTRO_NAME", None)
            os.environ.pop("WSL_INTEROP", None)
            try:
                # Native Linux / non-WSL2 must NOT trigger WSL2 warning
                res_native = run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        rank1_local_layers=None,
                        gpus=2,
                        worker="127.0.0.1:29950",
                        token="tok-wsl",
                        host="127.0.0.1",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 192.0,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000", "RTX PRO 6000"],
                        "link_gbps": 10.0,
                    },
                )
                self.assertEqual([c for c in res_native["checks"] if c["check"] == "wsl2"], [])

                os.environ["WSL_DISTRO_NAME"] = "Ubuntu-24.04"
                res = run_serve_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        rank1_local_layers=None,
                        gpus=2,
                        worker="127.0.0.1:29950",
                        token="tok-wsl",
                        host="127.0.0.1",
                        port=8090,
                        api_key=None,
                        unsafe_no_auth=False,
                        wire_fp8=False,
                        binary=str(fake_bin),
                        skip_worker_probe=True,
                        strict=False,
                        dry_run=True,
                    ),
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 2,
                        "total_vram_gib": 192.0,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000", "RTX PRO 6000"],
                        "link_gbps": 10.0,
                    },
                )
            finally:
                if prev is None:
                    os.environ.pop("WSL_DISTRO_NAME", None)
                else:
                    os.environ["WSL_DISTRO_NAME"] = prev
                if prev_i is not None:
                    os.environ["WSL_INTEROP"] = prev_i
            self.assertTrue(res["ok"])
            wsl_checks = [c for c in res["checks"] if c["check"] == "wsl2"]
            self.assertEqual(len(wsl_checks), 1)
            self.assertEqual(wsl_checks[0]["status"], "WARN")
            self.assertIn("networkingMode=mirrored", wsl_checks[0]["detail"])
            self.assertIn("/mnt/c", wsl_checks[0]["detail"])

    def test_download_idempotent_rerun_and_changed_k_and_missing_shard(self) -> None:
        """Re-running download or changing K in place stays filtered, complete, and restores full index."""
        cat = Catalog.load()
        full_idx = _make_realistic_index("deepseek-v41-flash")

        def _fake_hf(cmd: list[str], check: bool = False):
            local_dir = Path(cmd[cmd.index("--local-dir") + 1])
            local_dir.mkdir(parents=True, exist_ok=True)
            # Simulate real `hf download`: always overwrites modified model.safetensors.index.json
            # with the full upstream index and materializes included .safetensors shards.
            if "model.safetensors.index.json" in cmd:
                (local_dir / "model.safetensors.index.json").write_text(json.dumps(full_idx), encoding="utf-8")
            for i, tok in enumerate(cmd):
                if tok == "--include" and i + 1 < len(cmd):
                    pat = cmd[i + 1]
                    if pat == "model.safetensors.index.json":
                        (local_dir / pat).write_text(json.dumps(full_idx), encoding="utf-8")
                    elif pat.endswith(".safetensors"):
                        (local_dir / pat).write_bytes(b"0" * 64)
            return SimpleNamespace(returncode=0)

        def _fake_hf_keeps_local_index(cmd: list[str], check: bool = False):
            """Simulate `hf download` judging local index.json current and NOT rewriting it."""
            local_dir = Path(cmd[cmd.index("--local-dir") + 1])
            local_dir.mkdir(parents=True, exist_ok=True)
            for i, tok in enumerate(cmd):
                if tok == "--include" and i + 1 < len(cmd):
                    pat = cmd[i + 1]
                    if pat.endswith(".safetensors"):
                        (local_dir / pat).write_bytes(b"0" * 64)
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "dsv41-mac"
            # Run 1: K=20
            r1 = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="mac",
                    local_layers=20,
                    dir=str(out_dir),
                    index=None,
                    weights=None,
                    dry_run=False,
                ),
                catalog=cat,
                run_fn=_fake_hf,
            )
            self.assertTrue(r1["ok"])
            self.assertTrue(r1.get("index_filtered"))
            self.assertTrue((out_dir / "model.safetensors.index.full.json").is_file())
            idx1 = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            present1 = {p.name for p in out_dir.glob("*.safetensors")}
            self.assertEqual(set(idx1["weight_map"].values()) - present1, set())
            self.assertEqual(set(idx1["weight_map"].values()), set(r1["plan"]["shards"]))

            # Run 2 (exact same K=20): hf overwrites index.json with full index, download MUST re-filter!
            r2 = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="mac",
                    local_layers=20,
                    dir=str(out_dir),
                    index=None,
                    weights=None,
                    dry_run=False,
                ),
                catalog=cat,
                run_fn=_fake_hf,
            )
            self.assertTrue(r2["ok"])
            self.assertTrue(r2.get("index_filtered"))
            idx2 = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            present2 = {p.name for p in out_dir.glob("*.safetensors")}
            self.assertEqual(set(idx2["weight_map"].values()) - present2, set())
            self.assertEqual(set(idx2["weight_map"].values()), set(r1["plan"]["shards"]))

            # Run 3 (lower K=20 -> K=10 in place): MUST plan from full backup and fetch extra shards!
            r3 = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="mac",
                    local_layers=10,
                    dir=str(out_dir),
                    index=None,
                    weights=None,
                    dry_run=False,
                ),
                catalog=cat,
                run_fn=_fake_hf,
            )
            self.assertTrue(r3["ok"])
            self.assertGreater(len(r3["plan"]["shards"]), len(r1["plan"]["shards"]))
            idx3 = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            present3 = {p.name for p in out_dir.glob("*.safetensors")}
            self.assertEqual(set(idx3["weight_map"].values()) - present3, set())
            self.assertEqual(set(idx3["weight_map"].values()), set(r3["plan"]["shards"]))

            # Run 4 (subset -> all shards at K=0 when hf leaves stale filtered index untouched): restore full index!
            all_shards_idx = {
                "metadata": {"total_size": int(475.0 * (1024 ** 3))},
                "weight_map": {
                    f"model.layers.{layer_idx}.mlp.experts.0.gate_proj.weight": f"model-{1 + layer_idx // 14:05d}-of-00003.safetensors"
                    for layer_idx in range(40)
                },
            }
            out_restore = Path(td) / "dsv41-restore"
            r4_sub = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="mac",
                    local_layers=20,
                    dir=str(out_restore),
                    index=None,
                    weights=None,
                    dry_run=False,
                ),
                catalog=cat,
                index_data=all_shards_idx,
                run_fn=_fake_hf_keeps_local_index,
            )
            self.assertTrue(r4_sub.get("index_filtered"))
            r4_full = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="mac",
                    local_layers=0,
                    dir=str(out_restore),
                    index=None,
                    weights=None,
                    dry_run=False,
                ),
                catalog=cat,
                run_fn=_fake_hf_keeps_local_index,
            )
            self.assertTrue(r4_full["ok"])
            idx4 = json.loads((out_restore / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(len(idx4["weight_map"]), len(all_shards_idx["weight_map"]))
            self.assertNotIn("hybridafd_filtered_shards", idx4.get("metadata") or {})

            # Missing planned shard on disk MUST fail with ERR_WEIGHTS_MISMATCH
            def _partial_hf(cmd: list[str], check: bool = False):
                local_dir = Path(cmd[cmd.index("--local-dir") + 1])
                local_dir.mkdir(parents=True, exist_ok=True)
                (local_dir / r3["plan"]["shards"][0]).write_bytes(b"0" * 64)
                return SimpleNamespace(returncode=0)

            out_partial = Path(td) / "dsv41-partial"
            with self.assertRaises(HybridAFDError) as ctx_miss:
                run_download_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        role="mac",
                        local_layers=10,
                        dir=str(out_partial),
                        index=None,
                        weights=None,
                        dry_run=False,
                    ),
                    catalog=cat,
                    index_data=full_idx,
                    run_fn=_partial_hf,
                )
            self.assertEqual(ctx_miss.exception.code, "ERR_WEIGHTS_MISMATCH")

    def test_docker_entrypoint_compose_env_does_not_force_dsv41(self) -> None:
        """Default AFD_PEER_HOST in docker-compose.yml must not force hybridafd-dsv41-server; dsv41 is selected by HYBRIDAFD_COORDINATOR or fallback."""
        entrypoint = (REPO_ROOT / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
        self.assertNotIn("AFD_PEER_HOST", entrypoint)
        self.assertIn('HYBRIDAFD_COORDINATOR:-dsv41}" == "dsv41"', entrypoint)
        self.assertIn('! -x /opt/hybridafd/bin/hybridafd-server', entrypoint)

    def test_engine_k_bounds_and_rank1_guard(self) -> None:
        """DeepSeek [0, 26] engine bounds enforced across plan/download/worker/serve."""
        active = self._active_slugs()
        # 1. `plan --vram 24 --gpus 1 --mac-ram 128 --model auto` must never fit DeepSeek (VRAM/Mac too small)
        if active == {"deepseek-v41-flash"}:
            with self.assertRaises(HybridAFDError) as c_auto:
                run_plan_cmd(
                    SimpleNamespace(
                        preset=None,
                        list_presets=False,
                        vram=24,
                        gpus=1,
                        mac_ram=128,
                        gpu_arch="sm_120",
                        model="auto",
                    )
                )
            self.assertEqual(c_auto.exception.code, "ERR_VRAM_CAP")
        else:
            auto_res = run_plan_cmd(
                SimpleNamespace(
                    preset=None,
                    list_presets=False,
                    vram=24,
                    gpus=1,
                    mac_ram=128,
                    gpu_arch="sm_120",
                    model="auto",
                )
            )
            self.assertTrue(auto_res["ok"])
            self.assertNotEqual(auto_res["selected"]["model"], "deepseek-v41-flash")
            ds_cand = [c for c in auto_res["candidates"] if c["model"] == "deepseek-v41-flash"][0]
            self.assertFalse(ds_cand["fits"])

        # Explicit DeepSeek on 1x16 GiB + 512 GiB Mac must fail cleanly (base+DSpark+KV > usable VRAM)
        with self.assertRaises(HybridAFDError):
            run_plan_cmd(
                SimpleNamespace(
                    preset=None,
                    list_presets=False,
                    vram=16,
                    gpus=1,
                    mac_ram=512,
                    gpu_arch="sm_120",
                    model="deepseek-v41-flash",
                )
            )

        # 2. download, worker, and serve must reject DeepSeek K above split bound (max_local_layers=39)
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_dsv41_gpu_weights(Path(td) / "ds-gpu", local_layers=20)
            fake_bin = Path(td) / "hybridafd-dsv41-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            for bad_k in (40, 42):
                with self.assertRaises(HybridAFDError) as c_dl:
                    run_download_cmd(
                        SimpleNamespace(
                            model="deepseek-v41-flash",
                            role="gpu",
                            local_layers=bad_k,
                            dir=str(Path(td) / "out"),
                            index=None,
                            weights=None,
                            dry_run=True,
                        )
                    )
                self.assertEqual(c_dl.exception.code, "ERR_INVALID_ARGS")

                with self.assertRaises(HybridAFDError) as c_w:
                    run_worker_cmd(
                        SimpleNamespace(
                            model="deepseek-v41-flash",
                            weights=str(wdir),
                            local_layers=bad_k,
                            bind="127.0.0.1",
                            port=29950,
                            token="tok",
                            allow_peer=None,
                            unsafe_no_auth=False,
                            tuning=None,
                            binary=str(fake_bin),
                            strict=False,
                            dry_run=True,
                        ),
                        mac_probe_fn=lambda: {"os": "Linux"},
                    )
                self.assertEqual(c_w.exception.code, "ERR_INVALID_ARGS")

                with self.assertRaises(HybridAFDError) as c_s:
                    run_serve_cmd(
                        SimpleNamespace(
                            model="deepseek-v41-flash",
                            weights=str(wdir),
                            local_layers=bad_k,
                            rank1_local_layers=None,
                            gpus=2,
                            worker="127.0.0.1:29950",
                            token="tok",
                            host="127.0.0.1",
                            port=8090,
                            api_key=None,
                            unsafe_no_auth=False,
                            wire_fp8=False,
                            binary=str(fake_bin),
                            skip_worker_probe=True,
                            strict=False,
                            dry_run=True,
                        ),
                        gpu_probe_fn=lambda: {"driver_ok": False},
                    )
                self.assertEqual(c_s.exception.code, "ERR_INVALID_ARGS")

            if "minimax-m3-nvfp4" in active:
                mm_wdir = _make_fake_weights(Path(td) / "mm3-gpu")
                for bad_mm_k in (0, 1, 2):
                    with self.assertRaises(HybridAFDError) as c_mm_s:
                        run_serve_cmd(
                            SimpleNamespace(
                                model="minimax-m3-nvfp4",
                                weights=str(mm_wdir),
                                local_layers=bad_mm_k,
                                rank1_local_layers=None,
                                gpus=1,
                                worker="127.0.0.1:29951",
                                token="tok",
                                host="127.0.0.1",
                                port=8090,
                                api_key=None,
                                unsafe_no_auth=False,
                                wire_fp8=False,
                                binary=str(fake_bin),
                                skip_worker_probe=True,
                                strict=False,
                                dry_run=True,
                            ),
                            gpu_probe_fn=lambda: {"driver_ok": False},
                        )
                    self.assertEqual(c_mm_s.exception.code, "ERR_INVALID_ARGS")

    def test_cli_main_propagates_child_returncode(self) -> None:
        from unittest.mock import patch

        with patch("cli.main.run_monitor_cmd", return_value={"ok": True, "mode": "live", "returncode": 17}):
            rc = cli_main(["monitor", "--json"])
            self.assertEqual(rc, 17)

        if "qwen35-122b-q8" in self._active_slugs():
            with tempfile.TemporaryDirectory() as td:
                wdir = _make_fake_weights(Path(td) / "qwen-mac")
                fake_bin = Path(td) / "hybridafd-metal-affine"
                fake_bin.write_bytes(b"#!/bin/sh\n")
                res = run_worker_cmd(
                    SimpleNamespace(
                        model="qwen35-122b-q8",
                        weights=str(wdir),
                        local_layers=32,
                        bind="127.0.0.1",
                        port=29950,
                        token="tok",
                        allow_peer=None,
                        unsafe_no_auth=False,
                        tuning=None,
                        binary=str(fake_bin),
                        strict=False,
                        dry_run=True,
                    ),
                    mac_probe_fn=lambda: {"os": "Linux"},
                )
                self.assertIn("--drafter /srv/models/qwen35-122b-q8-drafter", res["gpu_serve_command"])

    def test_err_config_not_found_registered_and_raised_cleanly(self) -> None:
        import contextlib
        import io
        from unittest.mock import patch
        from cli.catalog import CatalogValidationError
        from cli.errors import ERROR_REGISTRY, error_codes_schema

        self.assertIn("ERR_CONFIG_NOT_FOUND", ERROR_REGISTRY)
        self.assertEqual(ERROR_REGISTRY["ERR_CONFIG_NOT_FOUND"].exit_code, 21)
        self.assertIn("--list-presets", ERROR_REGISTRY["ERR_UNSUPPORTED_MODEL"].default_fix)
        schema_codes = {entry["code"]: entry["exit_code"] for entry in error_codes_schema()}
        self.assertEqual(schema_codes.get("ERR_CONFIG_NOT_FOUND"), 21)
        self.assertEqual(schema_codes.get("ERR_BINARY_CHECKSUM"), 17)
        self.assertEqual(schema_codes.get("ERR_NETWORK"), 18)
        self.assertNotEqual(schema_codes.get("ERR_AUTH_REQUIRED"), 17)

        err = HybridAFDError("ERR_CONFIG_NOT_FOUND", "missing test config")
        self.assertEqual(err.code, "ERR_CONFIG_NOT_FOUND")
        self.assertEqual(err.exit_code, 21)
        self.assertEqual(err.to_dict()["code"], "ERR_CONFIG_NOT_FOUND")

        buf = io.StringIO()
        with patch("cli.main.Catalog.load", side_effect=CatalogValidationError("corrupt catalog")):
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["--help-json"])
        self.assertEqual(rc, 21)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["code"], "ERR_CONFIG_NOT_FOUND")

        # Real corrupt / non-UTF-8 / directory catalog files must raise CatalogValidationError (not uncaught OSError/JSONDecodeError)
        with tempfile.TemporaryDirectory() as td:
            bad_json = Path(td) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(CatalogValidationError):
                Catalog.load(bad_json)

            bad_utf8 = Path(td) / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe\xfd")
            with self.assertRaises(CatalogValidationError):
                Catalog.load(bad_utf8)

            dir_cat = Path(td) / "catalog_dir"
            dir_cat.mkdir()
            with self.assertRaises(CatalogValidationError):
                Catalog.load(dir_cat)

            buf2 = io.StringIO()
            with patch("cli.catalog.DEFAULT_CATALOG_PATH", bad_json):
                with contextlib.redirect_stdout(buf2):
                    rc2 = cli_main(["--help-json"])
            self.assertEqual(rc2, 21)
            self.assertEqual(json.loads(buf2.getvalue())["code"], "ERR_CONFIG_NOT_FOUND")

        if (REPO_ROOT / "cli" / "config.py").exists():
            from cli.config import load_config

            with tempfile.TemporaryDirectory() as td:
                missing_cfg = Path(td) / "does_not_exist.toml"
                with self.assertRaises(HybridAFDError) as ctx:
                    load_config(missing_cfg, require_exists=True)
                self.assertEqual(ctx.exception.code, "ERR_CONFIG_NOT_FOUND")
                self.assertEqual(ctx.exception.exit_code, 21)

    def test_plan_gpu_count_and_rank1_local_layers_guards(self) -> None:
        active = self._active_slugs()
        # 1. --gpus 3 rejected cleanly in plan
        with self.assertRaises(HybridAFDError) as c_gpu3:
            run_plan_cmd(
                SimpleNamespace(
                    list_presets=False,
                    preset=None,
                    vram=192.0,
                    vram_per_gpu=False,
                    gpus=3,
                    gpu_arch="sm_120",
                    mac_ram=512.0,
                    model="deepseek-v41-flash",
                    local_layers=None,
                    rank1_local_layers=None,
                    context=None,
                    slots=None,
                )
            )
        self.assertEqual(c_gpu3.exception.code, "ERR_INVALID_ARGS")

        # 2. --rank1-local-layers rejected cleanly for DeepSeek-V4.1-Flash in plan
        with self.assertRaises(HybridAFDError) as c_ds_r1:
            run_plan_cmd(
                SimpleNamespace(
                    list_presets=False,
                    preset=None,
                    vram=192.0,
                    vram_per_gpu=False,
                    gpus=2,
                    gpu_arch="sm_120",
                    mac_ram=512.0,
                    model="deepseek-v41-flash",
                    local_layers=None,
                    rank1_local_layers=24,
                    context=None,
                    slots=None,
                )
            )
        self.assertEqual(c_ds_r1.exception.code, "ERR_INVALID_ARGS")

        # 3. Optional multi-model lab checks when present in active catalog
        if "qwen35-122b-q8" in active:
            from cli.plan_cmd import compute_split

            cat = Catalog.load()
            qwen = cat.get_model("qwen35-122b-q8")
            split = compute_split(
                qwen,
                total_vram_gib=64.0,
                gpus=2,
                gpu_arch="sm_120",
                mac_ram_gib=128.0,
            )
            self.assertFalse(split["fits"])
            self.assertIn("1 CUDA GPU", split["reason"] or "")

        if "nemotron-3-super-120b-nvfp4" in active:
            res = run_plan_cmd(
                SimpleNamespace(
                    list_presets=False,
                    preset=None,
                    vram=96.0,
                    vram_per_gpu=False,
                    gpus=2,
                    gpu_arch="sm_120",
                    mac_ram=48.0,
                    model="nemotron-3-super-120b-nvfp4",
                    local_layers=None,
                    rank1_local_layers=65,
                    context=32768,
                    slots=8,
                )
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["selected"]["split"]["rank1_local_layers"], 65)

    def test_worker_ep2_tb5_rdma_flags(self) -> None:
        parser = build_parser()
        # Verify new EP transport, RDMA GID, and USB4 link-topology CLI parser options
        p_w = parser.parse_args([
            "worker", "--model", "deepseek-v41-flash", "--weights", "/tmp/w",
            "--ep-world", "2", "--ep-rank", "0", "--ep-transport", "tcp",
            "--rdma-gid", "3", "--link-topology", "dual_40g_usb4",
        ])
        self.assertEqual(p_w.ep_transport, "tcp")
        self.assertEqual(p_w.rdma_gid, "3")
        self.assertEqual(p_w.link_topology, "dual_40g_usb4")
        p_s = parser.parse_args([
            "serve", "--model", "deepseek-v41-flash", "--weights", "/tmp/w",
            "--worker", "127.0.0.1:29950", "--link-topology", "single_40g_usb4",
        ])
        self.assertEqual(p_s.link_topology, "single_40g_usb4")

        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_weights(Path(td) / "ds41-mac")
            fake_bin = Path(td) / "hybridafd-mac-worker"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            # Rank 0 valid EP=2 args
            r0 = run_worker_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(wdir),
                    local_layers=20,
                    bind="198.51.100.10",
                    port=29950,
                    token="secret-tok",
                    allow_peer=None,
                    unsafe_no_auth=False,
                    tuning=None,
                    binary=str(fake_bin),
                    ep_world=2,
                    ep_rank=0,
                    rdma_peer="198.51.100.11",
                    rdma_bind=None,
                    rdma_port=29960,
                    rdma_devs="rdma_en2,rdma_en13",
                    strict=False,
                    dry_run=True,
                ),
                mac_probe_fn=lambda: {"os": "Linux"},
            )
            self.assertEqual(r0["ep_world"], 2)
            self.assertEqual(r0["ep_rank"], 0)
            self.assertIn("--ep-world", r0["command"])
            self.assertIn("--rdma-peer", r0["command"])
            self.assertIn("rdma_en2,rdma_en13", r0["command"])

            # Rank 0 missing --rdma-peer fails fast
            with self.assertRaises(HybridAFDError) as ctx_miss:
                run_worker_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights=str(wdir),
                        local_layers=20,
                        bind="127.0.0.1",
                        port=29950,
                        token="secret-tok",
                        allow_peer=None,
                        unsafe_no_auth=False,
                        tuning=None,
                        binary=str(fake_bin),
                        ep_world=2,
                        ep_rank=0,
                        rdma_peer=None,
                        rdma_bind=None,
                        rdma_port=29960,
                        rdma_devs=None,
                        strict=False,
                        dry_run=True,
                    ),
                    mac_probe_fn=lambda: {"os": "Linux"},
                )
            self.assertEqual(ctx_miss.exception.code, "ERR_INVALID_ARGS")

            if "minimax-m3-nvfp4" in self._active_slugs():
                with self.assertRaises(HybridAFDError) as ctx_mod:
                    run_worker_cmd(
                        SimpleNamespace(
                            model="minimax-m3-nvfp4",
                            weights=str(wdir),
                            local_layers=12,
                            bind="127.0.0.1",
                            port=29951,
                            token="secret-tok",
                            allow_peer=None,
                            unsafe_no_auth=False,
                            tuning=None,
                            binary=str(fake_bin),
                            ep_world=2,
                            ep_rank=1,
                            rdma_peer=None,
                            rdma_bind="127.0.0.1",
                            rdma_port=29960,
                            rdma_devs=None,
                            strict=False,
                            dry_run=True,
                        ),
                        mac_probe_fn=lambda: {"os": "Linux"},
                    )
                self.assertEqual(ctx_mod.exception.code, "ERR_INVALID_ARGS")

            # --ep-world 2 without explicit token fails fast (must not auto-generate mismatched per-Mac tokens)
            import os
            import subprocess
            old_env_tok = os.environ.pop("HYBRIDAFD_TOKEN", None)
            try:
                with self.assertRaises(HybridAFDError) as ctx_tok:
                    run_worker_cmd(
                        SimpleNamespace(
                            model="deepseek-v41-flash",
                            weights="/nonexistent/path/checked/later",
                            local_layers=20,
                            bind="127.0.0.1",
                            port=29950,
                            token=None,
                            allow_peer=None,
                            unsafe_no_auth=False,
                            tuning=None,
                            binary="/nonexistent/bin",
                            ep_world=2,
                            ep_rank=0,
                            rdma_peer="198.51.100.11",
                            rdma_bind=None,
                            rdma_port=29960,
                            rdma_devs="rdma_en2,rdma_en13",
                            strict=False,
                            dry_run=False,
                        ),
                        mac_probe_fn=lambda: {"os": "Linux"},
                    )
                self.assertEqual(ctx_tok.exception.code, "ERR_AUTH_REQUIRED")
            finally:
                if old_env_tok is not None:
                    os.environ["HYBRIDAFD_TOKEN"] = old_env_tok

            # Duplicate --rdma-devs rejected before expensive checks
            with self.assertRaises(HybridAFDError) as ctx_dup:
                run_worker_cmd(
                    SimpleNamespace(
                        model="deepseek-v41-flash",
                        weights="/nonexistent/path",
                        local_layers=20,
                        bind="127.0.0.1",
                        port=29950,
                        token="secret-tok",
                        allow_peer=None,
                        unsafe_no_auth=False,
                        tuning=None,
                        binary="/nonexistent/bin",
                        ep_world=2,
                        ep_rank=0,
                        rdma_peer="198.51.100.11",
                        rdma_bind=None,
                        rdma_port=29960,
                        rdma_devs="rdma_en2,rdma_en2",
                        strict=False,
                        dry_run=False,
                    ),
                    mac_probe_fn=lambda: {"os": "Linux"},
                )
            self.assertEqual(ctx_dup.exception.code, "ERR_INVALID_ARGS")

            # start_hybrid_afd.sh (lab-only launcher; absent in public export) rejects --ep-world 3 and --ep-rank 1 cleanly under /bin/bash
            sh_path = REPO_ROOT / "scripts" / "start_hybrid_afd.sh"
            if sh_path.exists():
                p_world = subprocess.run(
                    ["/bin/bash", str(sh_path), "--ep-world", "3"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p_world.returncode, 2)
                self.assertIn("--ep-world must be 1 or 2", p_world.stderr)
                p_rank = subprocess.run(
                    ["/bin/bash", str(sh_path), "--ep-world", "2", "--ep-rank", "1", "--rdma-peer", "198.51.100.11"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p_rank.returncode, 2)
                self.assertIn("--ep-rank", p_rank.stderr)

    def test_ds41_dual_10gbe_striped_and_dspark7_cli_flags(self) -> None:
        """Verify dual_10gbe_striped and adaptive DSpark-7 CLI/launcher flags and fail-fast guards."""
        import subprocess
        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_fake_weights(Path(td) / "mac_w")
            dsv41_gpu = _make_fake_dsv41_gpu_weights(Path(td) / "dsv41_gpu", local_layers=20)
            fake_bin = Path(td) / "mock_bin"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            # 1. Worker Rank 0 & Rank 1 in dual_10gbe_striped mode (no --rdma-peer required!)
            for rank in (0, 1):
                w_args = parser.parse_args([
                    "worker", "--model", "deepseek-v41-flash", "--weights", str(wdir),
                    "--local-layers", "20", "--bind", "198.51.100.20", "--port", "29950",
                    "--token", "shared-secret", "--allow-peer", "198.51.100.10",
                    "--ep-world", "2", "--ep-rank", str(rank),
                    "--link-topology", "dual_10gbe_striped",
                    "--binary", str(fake_bin), "--dry-run", "--json",
                ])
                res_w = run_worker_cmd(w_args, mac_probe_fn=lambda: {"os": "Linux"})
                self.assertTrue(res_w["ok"])
                self.assertEqual(res_w["link_topology"], "dual_10gbe_striped")
                self.assertIn("--link-topology", res_w["command"])
                self.assertIn("dual_10gbe_striped", res_w["command"])
                self.assertNotIn("--rdma-peer", res_w["command"])
                self.assertIsNone(res_w["rdma_port"])

            # 2. Worker rejects dual_10gbe_striped with --ep-world 1
            w_bad = parser.parse_args([
                "worker", "--model", "deepseek-v41-flash", "--weights", str(wdir),
                "--local-layers", "20", "--bind", "127.0.0.1", "--token", "shared-secret",
                "--ep-world", "1", "--link-topology", "dual_10gbe_striped",
                "--binary", str(fake_bin), "--dry-run",
            ])
            with self.assertRaises(HybridAFDError) as ctx_w1:
                run_worker_cmd(w_bad, mac_probe_fn=lambda: {"os": "Linux"})
            self.assertEqual(ctx_w1.exception.code, "ERR_INVALID_ARGS")

            # 3. Serve exports dual_10gbe_striped + NIC0/NIC1 + adaptive DSpark-7 env vars
            s_args = parser.parse_args([
                "serve", "--model", "deepseek-v41-flash", "--weights", str(dsv41_gpu),
                "--local-layers", "20", "--worker", "198.51.100.20:29950",
                "--link-topology", "dual_10gbe_striped",
                "--worker-peer1", "198.51.100.21:29950",
                "--nic0-iface", "enp74s0", "--nic0-src-ip", "198.51.100.10",
                "--nic1-iface", "enp3s0", "--nic1-src-ip", "198.51.100.11",
                "--dspark-block", "7", "--dspark-policy", "adaptive", "--dspark-min-k", "2",
                "--token", "shared-secret", "--binary", str(fake_bin),
                "--skip-worker-probe", "--dry-run", "--json",
            ])
            res_s = run_serve_cmd(
                s_args,
                gpu_probe_fn=lambda: {
                    "driver_ok": True, "gpus": 2, "total_vram_gib": 192.0,
                    "arch": "sm_120", "names": ["RTX PRO 6000", "RTX PRO 6000"], "link_gbps": 10.0,
                },
            )
            self.assertTrue(res_s["ok"])
            self.assertEqual(res_s["link_topology"], "dual_10gbe_striped")
            self.assertEqual(res_s["worker_peer1"], "198.51.100.21:29950")
            self.assertEqual(res_s["dspark_block"], 7)
            self.assertEqual(res_s["dspark_policy"], "adaptive")
            self.assertEqual(res_s["env"]["AFD_LINK_TOPOLOGY"], "dual_10gbe_striped")
            self.assertEqual(res_s["env"]["AFD_PEER1_HOST"], "198.51.100.21")
            self.assertEqual(res_s["env"]["AFD_PEER1_PORT"], "29950")
            self.assertEqual(res_s["env"]["AFD_NIC0_IFACE"], "enp74s0")
            self.assertEqual(res_s["env"]["AFD_NIC0_SRC_IP"], "198.51.100.10")
            self.assertEqual(res_s["env"]["AFD_NIC1_IFACE"], "enp3s0")
            self.assertEqual(res_s["env"]["AFD_NIC1_SRC_IP"], "198.51.100.11")
            self.assertEqual(res_s["env"]["AFD_DSPARK_BLOCK"], "7")
            self.assertEqual(res_s["env"]["AFD_DSPARK_POLICY"], "adaptive")
            self.assertEqual(res_s["env"]["AFD_DSPARK_MIN_K"], "2")

            # 4. Serve supports deterministic fixed-5 override
            s_fixed = parser.parse_args([
                "serve", "--model", "deepseek-v41-flash", "--weights", str(dsv41_gpu),
                "--local-layers", "20", "--worker", "127.0.0.1:29950",
                "--dspark-block", "5", "--dspark-policy", "fixed",
                "--binary", str(fake_bin), "--skip-worker-probe", "--dry-run",
            ])
            res_fixed = run_serve_cmd(s_fixed, gpu_probe_fn=lambda: {"driver_ok": False})
            self.assertEqual(res_fixed["env"]["AFD_DSPARK_BLOCK"], "5")
            self.assertEqual(res_fixed["env"]["AFD_DSPARK_POLICY"], "fixed")

            # 5. Serve rejects dual_10gbe_striped without --worker-peer1
            s_missing_p1 = parser.parse_args([
                "serve", "--model", "deepseek-v41-flash", "--weights", str(dsv41_gpu),
                "--worker", "127.0.0.1:29950", "--link-topology", "dual_10gbe_striped",
                "--binary", str(fake_bin), "--skip-worker-probe", "--dry-run",
            ])
            with self.assertRaises(HybridAFDError) as ctx_p1:
                run_serve_cmd(s_missing_p1, gpu_probe_fn=lambda: {"driver_ok": False})
            self.assertEqual(ctx_p1.exception.code, "ERR_INVALID_ARGS")

            # 6. start_hybrid_afd.sh bash 3.2 validation guards
            sh_path = REPO_ROOT / "scripts" / "start_hybrid_afd.sh"
            if sh_path.exists():
                p_topo = subprocess.run(["/bin/bash", str(sh_path), "--link-topology", "bogus"], capture_output=True, text=True)
                self.assertEqual(p_topo.returncode, 2)
                p_need_ep2 = subprocess.run(["/bin/bash", str(sh_path), "--link-topology", "dual_10gbe_striped", "--peer1", "198.51.100.21"], capture_output=True, text=True)
                self.assertEqual(p_need_ep2.returncode, 2)
                p_need_p1 = subprocess.run(["/bin/bash", str(sh_path), "--ep-world", "2", "--link-topology", "dual_10gbe_striped"], capture_output=True, text=True)
                self.assertEqual(p_need_p1.returncode, 2)
                p_bad_blk = subprocess.run(["/bin/bash", str(sh_path), "--dspark-block", "9"], capture_output=True, text=True)
                self.assertEqual(p_bad_blk.returncode, 2)
                p_bad_pol = subprocess.run(["/bin/bash", str(sh_path), "--dspark-policy", "magic"], capture_output=True, text=True)
                self.assertEqual(p_bad_pol.returncode, 2)

    def test_ds41_1gpu_engram_nvme_and_2mac_ep2_planning(self) -> None:
        """1-GPU DS41 (RTX PRO 6000 & RTX 5090 + 512GB Mac),
        EP=2 sharded 2-Mac planning (~70 GiB/Mac), and --engram-offload nvme CLI wiring."""
        parser = build_parser()

        # 1. 1x RTX PRO 6000 (96 GiB) + 512 GB Mac Studio -> fits cleanly with K=10 (measured receipt!)
        p_6000 = run_plan_cmd(
            parser.parse_args([
                "plan", "--vram", "96", "--gpus", "1", "--mac-ram", "512",
                "--model", "deepseek-v41-flash", "--engram-offload", "nvme",
            ])
        )
        self.assertTrue(p_6000["ok"])
        sel6 = p_6000["selected"]
        self.assertTrue(sel6["fits"])
        self.assertEqual(sel6["hardware"]["gpus"], 1)
        self.assertGreaterEqual(sel6["split"]["local_layers"], 8)
        self.assertLessEqual(sel6["split"]["local_layers"], 11)
        self.assertEqual(sel6["split"]["engram_host_ram_gib"], 0.0)
        self.assertEqual(sel6["split"]["engram_offload"], "nvme")
        # 1x RTX PRO 6000 DS41 receipt was archived into benchmarks/archive/ in the v0.3.0
        # 16-anchor rotation (DeepSeek 3 -> 2), so active presets no longer mark it measured.
        self.assertEqual(sel6["performance"]["source"], "unmeasured")
        self.assertIsNone(sel6["performance"]["tok_s"])
        self.assertIn("--gpus 1", sel6["commands"]["gpu_serve"])
        self.assertIn("--engram-offload nvme", sel6["commands"]["gpu_serve"])

        # 2. 1x RTX 5090 (32 GiB) + 512 GB Mac Studio -> fits cleanly at K=0..1; K=0 @ 64K matches measured SIM receipt!
        p_5090 = run_plan_cmd(
            parser.parse_args([
                "plan", "--vram", "32", "--gpus", "1", "--mac-ram", "512",
                "--model", "deepseek-v41-flash", "--engram-offload", "nvme",
            ])
        )
        self.assertTrue(p_5090["ok"])
        sel5 = p_5090["selected"]
        self.assertTrue(sel5["fits"])
        self.assertIn(sel5["split"]["local_layers"], (0, 1))
        self.assertLessEqual(sel5["split"]["gpu_total_gib"], sel5["hardware"]["usable_vram_gib"] + 0.05)
        self.assertLessEqual(sel5["split"]["mac_total_gib"], 440.0)
        # Explicit 131K context exceeds the 64K SIM receipt envelope -> estimated (not measured!)
        p_5090_k0_131k = run_plan_cmd(
            parser.parse_args([
                "plan", "--vram", "32", "--gpus", "1", "--mac-ram", "512",
                "--model", "deepseek-v41-flash", "--local-layers", "0",
                "--context", "131072", "--engram-offload", "nvme",
            ])
        )
        self.assertTrue(p_5090_k0_131k["ok"])
        self.assertEqual(p_5090_k0_131k["selected"]["performance"]["source"], "estimated")
        # Matching 64K context + Async-NVMe Engram -> measured!
        p_5090_k0 = run_plan_cmd(
            parser.parse_args([
                "plan", "--vram", "32", "--gpus", "1", "--mac-ram", "512",
                "--model", "deepseek-v41-flash", "--local-layers", "0",
                "--context", "65536", "--engram-offload", "nvme",
            ])
        )
        self.assertTrue(p_5090_k0["ok"])
        self.assertEqual(p_5090_k0["selected"]["performance"]["source"], "measured")

        # 2b. Unmeasured custom VRAM (48 GiB) + 512 GB Mac -> honestly reports unmeasured
        p_48 = run_plan_cmd(
            parser.parse_args([
                "plan", "--vram", "48", "--gpus", "1", "--mac-ram", "512",
                "--model", "deepseek-v41-flash", "--engram-offload", "nvme",
            ])
        )
        self.assertTrue(p_48["ok"])
        self.assertEqual(p_48["selected"]["performance"]["source"], "unmeasured")
        self.assertIsNone(p_48["selected"]["performance"]["tok_s"])

        # 3. 2x RTX PRO 6000 (192 GiB) + 2x 128 GB Mac Studio EP=2 (dual_10gbe_striped)
        #    Per-Mac wired footprint drops to ~70.3 GiB/Mac (<= 104 GiB wired cap on 128 GB Mac)!
        p_ep2 = run_plan_cmd(
            parser.parse_args([
                "plan", "--vram", "192", "--gpus", "2", "--mac-ram", "128",
                "--mac-count", "2", "--link-topology", "dual_10gbe_striped",
                "--model", "deepseek-v41-flash",
            ])
        )
        self.assertTrue(p_ep2["ok"])
        sel_ep = p_ep2["selected"]
        self.assertTrue(sel_ep["fits"])
        self.assertEqual(sel_ep["hardware"]["mac_count"], 2)
        self.assertEqual(sel_ep["hardware"]["link_topology"], "dual_10gbe_striped")
        self.assertGreaterEqual(sel_ep["split"]["local_layers"], 20)
        self.assertTrue(sel_ep.get("solver_optimized"))
        self.assertLess(sel_ep["split"]["mac_total_gib"], 75.0)
        self.assertEqual(sel_ep["performance"]["source"], "unmeasured")
        self.assertIn("--ep-world 2 --ep-rank 0 --link-topology dual_10gbe_striped", sel_ep["commands"]["mac_worker_rank0"])
        self.assertIn("--ep-world 2 --ep-rank 1 --link-topology dual_10gbe_striped", sel_ep["commands"]["mac_worker_rank1"])
        self.assertIn("--link-topology dual_10gbe_striped --worker-peer1", sel_ep["commands"]["gpu_serve"])

        # Same 128 GB Mac with --mac-count 1 cannot fit 20 remote layers (139.2 GiB > 104 GiB cap)!
        with self.assertRaises(HybridAFDError) as ctx_1mac:
            run_plan_cmd(
                parser.parse_args([
                    "plan", "--vram", "192", "--gpus", "2", "--mac-ram", "128",
                    "--mac-count", "1", "--model", "deepseek-v41-flash",
                ])
            )
        self.assertEqual(ctx_1mac.exception.code, "ERR_MAC_MEMORY_CAP")

        # 4. Roundtrip worker + serve for 1-GPU K=0 + --engram-offload nvme AND 128GB Mac EP=2 worker!
        with tempfile.TemporaryDirectory() as td:
            dsv41_k0 = _make_fake_dsv41_gpu_weights(Path(td) / "ds-k0", local_layers=0)
            mac_wdir = _make_fake_weights(Path(td) / "ds-mac")
            fake_bin = Path(td) / "fake_bin"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            s_k0 = parser.parse_args([
                "serve", "--model", "deepseek-v41-flash", "--weights", str(dsv41_k0),
                "--local-layers", "0", "--gpus", "1", "--engram-offload", "nvme",
                "--worker", "127.0.0.1:29950", "--binary", str(fake_bin),
                "--skip-worker-probe", "--dry-run",
            ])
            res_k0 = run_serve_cmd(
                s_k0,
                gpu_probe_fn=lambda: {
                    "driver_ok": True, "gpus": 1, "total_vram_gib": 32.0,
                    "arch": "sm_120", "names": ["RTX 5090"], "link_gbps": 10.0,
                },
            )
            self.assertTrue(res_k0["ok"])
            self.assertEqual(res_k0["gpus"], 1)
            self.assertEqual(res_k0["env"]["AFD_TP_SIZE"], "1")
            self.assertEqual(res_k0["env"]["AFD_LOCAL_LAYERS"], "0")
            self.assertEqual(res_k0["env"]["AFD_ENGRAM_OFFLOAD"], "nvme")

            # EP=2 worker on 128 GB Mac passes wired memory cap (~70.3 <= 104 GiB)
            w_ep2 = parser.parse_args([
                "worker", "--model", "deepseek-v41-flash", "--weights", str(mac_wdir),
                "--local-layers", "20", "--bind", "127.0.0.1", "--token", "shared-tok",
                "--ep-world", "2", "--ep-rank", "1", "--link-topology", "dual_10gbe_striped",
                "--binary", str(fake_bin), "--dry-run",
            ])
            res_w = run_worker_cmd(
                w_ep2,
                mac_probe_fn=lambda: {
                    "os": "Darwin", "arch": "arm64", "ram_gib": 128.0,
                    "wired_limit_mb": 0, "swap_used_mb": 0.0, "chip_slug": "apple_m4_max",
                },
            )
            self.assertTrue(res_w["ok"])
            self.assertLess(res_w["est_mac_gib"], 75.0)
            mem_chk = [c for c in res_w["checks"] if c["check"] == "mac_memory"][0]
            self.assertEqual(mem_chk["status"], "PASS")

    def test_dgx_spark_multihost_tp2_and_cuda_tuning_wiring_and_tune_errors(self) -> None:
        from cli.tune_cmd import run_tune_cmd

        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            dsv41_k20 = _make_fake_dsv41_gpu_weights(Path(td) / "ds_k20", local_layers=20)
            fake_coord = Path(td) / "hybridafd-dsv41-server"
            fake_rank1 = Path(td) / "hybridafd-dsv41-rank1"
            fake_coord.write_bytes(b"#!/bin/sh\n")
            fake_rank1.write_bytes(b"#!/bin/sh\n")

            def spark_probe():
                return {
                    "driver_ok": True,
                    "gpus": 1,
                    "total_vram_gib": 121.7,
                    "arch": "sm_121",
                    "names": ["NVIDIA GB10"],
                    "link_gbps": 2.5,
                }

            # Rank 1 requires auth token when --tp-master is non-loopback
            r1_no_tok = parser.parse_args([
                "serve", "--model", "deepseek-v41-flash", "--weights", str(dsv41_k20),
                "--local-layers", "20", "--gpus", "2", "--tp-rank", "1",
                "--tp-master", "198.51.100.20", "--binary", str(fake_rank1), "--dry-run",
            ])
            with self.assertRaises(HybridAFDError) as ctx:
                run_serve_cmd(r1_no_tok, gpu_probe_fn=spark_probe)
            self.assertEqual(ctx.exception.code, "ERR_AUTH_REQUIRED")

            # Rank 1 with token succeeds on 1x GB10 host without needing --worker
            r1_ok = parser.parse_args([
                "serve", "--model", "deepseek-v41-flash", "--weights", str(dsv41_k20),
                "--local-layers", "20", "--gpus", "2", "--tp-rank", "1",
                "--tp-master", "198.51.100.20", "--tp-port", "29970",
                "--token", "spark-secret", "--binary", str(fake_rank1), "--dry-run",
            ])
            res_r1 = run_serve_cmd(r1_ok, gpu_probe_fn=spark_probe)
            self.assertTrue(res_r1["ok"])
            self.assertEqual(res_r1["tp_rank"], 1)
            self.assertEqual(res_r1["env"]["AFD_TP_RANK"], "1")
            self.assertEqual(res_r1["env"]["AFD_TP_MASTER"], "198.51.100.20")
            self.assertEqual(res_r1["env"]["AFD_TP_TOKEN"], "<redacted>")
            self.assertIn("sm_121_mxfp4.json", res_r1["env"].get("HYBRIDAFD_TUNING_JSON", ""))

            # Rank 0 wires sm_121_mxfp4.json and AFD_TP_RANK=0
            r0_ok = parser.parse_args([
                "serve", "--model", "deepseek-v41-flash", "--weights", str(dsv41_k20),
                "--local-layers", "20", "--gpus", "2", "--tp-rank", "0",
                "--tp-master", "198.51.100.20", "--token", "spark-secret",
                "--worker", "198.51.100.10:29950", "--engram-offload", "nvme",
                "--binary", str(fake_coord), "--skip-worker-probe", "--dry-run",
            ])
            res_r0 = run_serve_cmd(r0_ok, gpu_probe_fn=spark_probe)
            self.assertTrue(res_r0["ok"])
            self.assertEqual(res_r0["env"]["AFD_TP_RANK"], "0")
            self.assertIn("sm_121_mxfp4.json", res_r0["env"].get("HYBRIDAFD_TUNING_JSON", ""))

            # Download pre-index dry-run reports full 475 GiB + staging disk for DS41 GPU role
            dl_res = run_download_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    role="gpu",
                    local_layers=20,
                    dir=str(Path(td) / "dl_raw"),
                    index=None,
                    weights=None,
                    dry_run=True,
                ),
            )
            self.assertGreaterEqual(dl_res["plan"]["estimated_download_gib"], 470.0)
            self.assertGreater(dl_res["plan"]["estimated_staging_disk_gib"], 700.0)

            # tune_cmd converts invalid batches / missing replay table into typed HybridAFDError
            # (including on Linux before dispatching to CUDA autotuner / nvcc)
            with self.assertRaises(HybridAFDError) as bad_b:
                run_tune_cmd(SimpleNamespace(quant="mxfp4", shape="auto", batches="abc"))
            self.assertEqual(bad_b.exception.code, "ERR_INVALID_ARGS")
            with unittest.mock.patch("cli.tune_cmd.platform.system", return_value="Linux"):
                with self.assertRaises(HybridAFDError) as bad_b_linux:
                    run_tune_cmd(SimpleNamespace(quant="mxfp4", shape="auto", batches="abc"))
                self.assertEqual(bad_b_linux.exception.code, "ERR_INVALID_ARGS")

            with self.assertRaises(HybridAFDError) as miss_t:
                run_tune_cmd(
                    SimpleNamespace(
                        quant="mxfp4",
                        shape="auto",
                        batches="1",
                        out=str(Path(td) / "does_not_exist.json"),
                        replay_only=True,
                        verify_only=False,
                        skip_replay=False,
                        warmup=1,
                        iters=1,
                        rebuild=False,
                        deterministic=True,
                        stability_runs=1,
                        strict_stability=False,
                        align_offset=0,
                        rounds=1,
                        hysteresis_pct=1.5,
                    ),
                    cwd=Path(td),
                )
            self.assertEqual(miss_t.exception.code, "ERR_CONFIG_NOT_FOUND")

    def test_plan_solver_goal_optimization_sku_guards_and_disk_space_check(self) -> None:
        """P1-5, P2-9, P2-10, P2-13: plan optimizes K via solve_placement, fails on unknown SKU, checks disk space."""
        from cli.download_cmd import check_disk_space_gib

        parser = build_parser()
        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.public_models(include_lab=False)}

        # P1-5: Explicit --model optimizes K via solve_placement per --goal (not fixed legacy K=7!)
        if "qwen4-35b-bf16" in active_slugs:
            p_c1 = run_plan_cmd(
                parser.parse_args(
                    ["plan", "--vram", "32", "--mac-ram", "96", "--model", "qwen4-35b-bf16", "--goal", "c1"]
                ),
                catalog=cat,
            )
            p_ctx = run_plan_cmd(
                parser.parse_args(
                    ["plan", "--vram", "32", "--mac-ram", "96", "--model", "qwen4-35b-bf16", "--goal", "context"]
                ),
                catalog=cat,
            )
            self.assertTrue(p_c1["selected"].get("solver_optimized"))
            self.assertTrue(p_ctx["selected"].get("solver_optimized"))
            self.assertGreater(
                p_c1["selected"]["split"]["local_layers"],
                p_ctx["selected"]["split"]["local_layers"],
            )

        # P2-9: Unknown --gpu-sku / --mac-sku fail closed with ERR_INVALID_ARGS
        with self.assertRaises(HybridAFDError) as bad_gpu:
            run_plan_cmd(
                parser.parse_args(["plan", "--vram", "32", "--mac-ram", "96", "--gpu-sku", "nvidia_bogus_999"]),
                catalog=cat,
            )
        self.assertEqual(bad_gpu.exception.code, "ERR_INVALID_ARGS")

        with self.assertRaises(HybridAFDError) as bad_mac:
            run_plan_cmd(
                parser.parse_args(["plan", "--vram", "32", "--mac-ram", "96", "--mac-sku", "apple_m99_bogus"]),
                catalog=cat,
            )
        self.assertEqual(bad_mac.exception.code, "ERR_INVALID_ARGS")

        # P2-10: Explicit --model + BYO-eval goal without --intelligence-file raises ERR_NON_INTERACTIVE_MISSING_ARG
        with self.assertRaises(HybridAFDError) as miss_intel:
            run_plan_cmd(
                parser.parse_args(
                    ["plan", "--vram", "96", "--mac-ram", "256", "--model", "deepseek-v41-flash", "--goal", "pareto"]
                ),
                catalog=cat,
            )
        self.assertEqual(miss_intel.exception.code, "ERR_NON_INTERACTIVE_MISSING_ARG")

        # P2-13: Insufficient disk space raises ERR_DISK_SPACE (exit 24)
        def fake_du(_p):
            return SimpleNamespace(total=100 * 1024**3, used=90 * 1024**3, free=10 * 1024**3)

        with self.assertRaises(HybridAFDError) as low_disk:
            check_disk_space_gib(Path("/tmp"), 50.0, disk_usage_fn=fake_du)
        self.assertEqual(low_disk.exception.code, "ERR_DISK_SPACE")
        self.assertEqual(low_disk.exception.exit_code, 24)

    def test_p2_3_single_gpu_only_never_falls_back_to_tp2_and_solver_bugs_propagate(self) -> None:
        """P2-3: single_gpu_only models (Qwen4-BF16) reject TP=2 on 2x32 GiB + 48 GB and unexpected solver errors propagate."""
        from unittest import mock

        parser = build_parser()
        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.public_models(include_lab=False)}

        if "qwen4-35b-bf16" in active_slugs:
            # Explicit --model qwen4-35b-bf16 on 2x 32 GiB + 48 GB MUST reject TP=2 (never fall back to legacy TP=2!)
            with self.assertRaises(HybridAFDError) as q4_tp2:
                run_plan_cmd(
                    parser.parse_args(
                        ["plan", "--vram", "64", "--gpus", "2", "--mac-ram", "48", "--model", "qwen4-35b-bf16"]
                    ),
                    catalog=cat,
                )
            self.assertEqual(q4_tp2.exception.code, "ERR_INVALID_ARGS")
            self.assertIn("runs on 1 CUDA GPU", q4_tp2.exception.message)

            # Under --model auto on 2x 32 GiB + 48 GB, qwen4-35b-bf16 MUST NOT appear as a fitting TP=2 candidate
            if "nemotron-3-super-120b-nvfp4" in active_slugs:
                auto_plan = run_plan_cmd(
                    parser.parse_args(["plan", "--vram", "64", "--gpus", "2", "--mac-ram", "48", "--model", "auto"]),
                    catalog=cat,
                )
                q4_cand = next(c for c in auto_plan["candidates"] if c["model"] == "qwen4-35b-bf16")
                self.assertFalse(q4_cand["fits"])
                self.assertNotEqual(auto_plan["selected"]["model"], "qwen4-35b-bf16")
            else:
                with self.assertRaises(HybridAFDError) as auto_err:
                    run_plan_cmd(
                        parser.parse_args(["plan", "--vram", "64", "--gpus", "2", "--mac-ram", "48", "--model", "auto"]),
                        catalog=cat,
                    )
                self.assertEqual(auto_err.exception.code, "ERR_VRAM_CAP")

        # Unexpected internal solver errors MUST propagate (no bare `except Exception: pass`!)
        target_slug = "qwen4-35b-bf16" if "qwen4-35b-bf16" in active_slugs else "deepseek-v41-flash"
        vram_arg = "32" if target_slug == "qwen4-35b-bf16" else "96"
        mac_arg = "96" if target_slug == "qwen4-35b-bf16" else "512"
        with mock.patch("cli.plan_cmd.solve_placement", side_effect=RuntimeError("unexpected solver bug")):
            with self.assertRaises(RuntimeError) as boom:
                run_plan_cmd(
                    parser.parse_args(["plan", "--vram", vram_arg, "--mac-ram", mac_arg, "--model", target_slug]),
                    catalog=cat,
                )
            self.assertIn("unexpected solver bug", str(boom.exception))

    def test_cli_version_matches_repo_version_file(self) -> None:
        from cli.main import CLI_VERSION, help_json_payload

        expected = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(CLI_VERSION, expected)
        self.assertEqual(help_json_payload()["version"], expected)

    def test_standalone_single_gpu_bf16_fp8_sandwich_flags(self) -> None:
        from unittest import mock

        if not any(m.get("slug") == "qwen4-35b-bf16" for m in Catalog.load().models):
            self.skipTest("qwen4-35b-bf16 not shipped in this release projection")

        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            bf16_dir = _make_fake_weights(Path(td) / "qwen4_bf16")
            fp8_dir = _make_fake_weights(Path(td) / "qwen4_fp8")
            fake_bin = Path(td) / "hybridafd-server"
            fake_bin.write_bytes(b"#!/bin/sh\n")

            ns = parser.parse_args(
                [
                    "serve",
                    "--model",
                    "qwen4-35b-bf16",
                    "--weights",
                    str(bf16_dir),
                    "--fp8-weights",
                    str(fp8_dir),
                    "--local-layer-mask",
                    "0-1,3-5,7,9-10",
                    "--standalone",
                    "--binary",
                    str(fake_bin),
                    "--dry-run",
                ]
            )
            with mock.patch("platform.system", return_value="Linux"):
                res = run_serve_cmd(
                    ns,
                    gpu_probe_fn=lambda: {
                        "driver_ok": True,
                        "gpus": 1,
                        "total_vram_gib": 96.0,
                        "arch": "sm_120",
                        "names": ["RTX PRO 6000"],
                        "link_gbps": 100.0,
                    },
                )
            self.assertTrue(res["ok"])
            self.assertEqual(res["env"]["AFD_LOCAL_FP8_WEIGHTS_DIR"], str(fp8_dir))
            self.assertEqual(res["env"]["AFD_LOCAL_LAYER_MASK"], "0x6bb")
            self.assertEqual(res["env"]["AFD_REMOTE_QUANT"], "fp8")
            self.assertIn("AFD_LOCAL_LAYERS", res["env_unset"])

            # Reject --fp8-weights without --standalone
            ns_split = parser.parse_args(
                [
                    "serve",
                    "--model",
                    "qwen4-35b-bf16",
                    "--weights",
                    str(bf16_dir),
                    "--fp8-weights",
                    str(fp8_dir),
                    "--local-layers",
                    "8",
                    "--worker",
                    "127.0.0.1:29950",
                    "--binary",
                    str(fake_bin),
                    "--skip-worker-probe",
                    "--dry-run",
                ]
            )
            with mock.patch("platform.system", return_value="Linux"):
                with self.assertRaises(HybridAFDError) as err_split:
                    run_serve_cmd(
                        ns_split,
                        gpu_probe_fn=lambda: {
                            "driver_ok": True,
                            "gpus": 1,
                            "total_vram_gib": 96.0,
                            "arch": "sm_120",
                            "names": ["RTX PRO 6000"],
                            "link_gbps": 100.0,
                        },
                    )
            self.assertEqual(err_split.exception.code, "ERR_INVALID_ARGS")

            # Reject --fp8-weights on non-qwen4-35b-bf16 model
            ns_wrong_model = parser.parse_args(
                [
                    "serve",
                    "--model",
                    "qwen4-35b-fp8",
                    "--weights",
                    str(fp8_dir),
                    "--fp8-weights",
                    str(fp8_dir),
                    "--local-layers",
                    "8",
                    "--standalone",
                    "--binary",
                    str(fake_bin),
                    "--dry-run",
                ]
            )
            with mock.patch("platform.system", return_value="Linux"):
                with self.assertRaises(HybridAFDError) as err_model:
                    run_serve_cmd(
                        ns_wrong_model,
                        gpu_probe_fn=lambda: {
                            "driver_ok": True,
                            "gpus": 1,
                            "total_vram_gib": 96.0,
                            "arch": "sm_120",
                            "names": ["RTX PRO 6000"],
                            "link_gbps": 100.0,
                        },
                    )
            self.assertEqual(err_model.exception.code, "ERR_UNSUPPORTED_MODEL")

            # Reject --fp8-weights on macOS standalone
            with mock.patch("platform.system", return_value="Darwin"):
                with self.assertRaises(HybridAFDError) as err_mac:
                    run_serve_cmd(
                        ns,
                        mac_probe_fn=lambda: {
                            "os": "Darwin",
                            "arch": "arm64",
                            "ram_gib": 128.0,
                            "wired_limit_mb": 0,
                            "swap_used_mb": 0.0,
                            "chip_slug": "apple_m5_max",
                        },
                    )
            self.assertEqual(err_mac.exception.code, "ERR_UNSUPPORTED_MODEL")


class TestServeDeclarativeCapabilities(unittest.TestCase):
    """Verify every migrated serve capability across all catalog models and synthetic fallbacks."""

    def test_every_catalog_model_declares_and_matches_capabilities(self) -> None:
        from unittest import mock
        from cli.ports import DEFAULT_WORKER_PORT
        from cli.serve_cmd import (
            AFD_WIRE_MAGIC,
            AFD_WIRE_MAGIC_AFFINE,
            AFD_WIRE_MAGIC_EP_EXT,
            _wire_magic_for_model,
            format_serve_human,
            resolve_coordinator_binary,
        )

        cat = Catalog.load()
        parser = build_parser()
        fake_gpu_1 = {
            "driver_ok": True,
            "gpus": 1,
            "total_vram_gib": 96.0,
            "arch": "sm_120",
            "names": ["RTX PRO 6000"],
            "link_gbps": 100.0,
        }
        fake_gpu_2 = {
            "driver_ok": True,
            "gpus": 2,
            "total_vram_gib": 192.0,
            "arch": "sm_120",
            "names": ["RTX PRO 6000", "RTX PRO 6000"],
            "link_gbps": 100.0,
        }

        expected_magic = {
            "deepseek-v41-flash": AFD_WIRE_MAGIC,
            "minimax-m3-nvfp4": AFD_WIRE_MAGIC_EP_EXT,
            "nemotron-3-super-120b-nvfp4": AFD_WIRE_MAGIC_EP_EXT,
            "qwen4-35b-fp8": AFD_WIRE_MAGIC_EP_EXT,
            "qwen4-35b-bf16": AFD_WIRE_MAGIC_EP_EXT,
            "inkling2-mini-nvfp4": AFD_WIRE_MAGIC,
            "inkling2-small-nvfp4": AFD_WIRE_MAGIC,
            "ergo-1.1t-mxfp4": AFD_WIRE_MAGIC,
            "hy4-flash-fp8": AFD_WIRE_MAGIC_EP_EXT,
        }
        expected_binary = {
            "deepseek-v41-flash": "hybridafd-dsv41-server",
            "ergo-1.1t-mxfp4": "hybridafd-ergo-server",
        }
        expected_tuning_slugs = {"deepseek-v41-flash", "qwen4-35b-bf16", "qwen4-35b-fp8"}
        single_gpu_slugs = {
            "qwen4-35b-fp8",
            "qwen4-35b-bf16",
            "hy4-flash-fp8",
        }

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HYBRIDAFD_TUNING_JSON", None)
            os.environ.pop("AFD_ENGRAM_OFFLOAD", None)
            for model in cat.models:
                slug = model["slug"]
                with self.subTest(slug=slug):
                    caps = model.get("capabilities")
                    self.assertIsInstance(caps, dict, f"{slug} missing declarative capabilities")
                    if slug in expected_magic:
                        self.assertEqual(_wire_magic_for_model(model), expected_magic[slug])
                    else:
                        self.assertIn(_wire_magic_for_model(model), (AFD_WIRE_MAGIC, AFD_WIRE_MAGIC_AFFINE, AFD_WIRE_MAGIC_EP_EXT))
                    self.assertEqual(
                        resolve_coordinator_binary(model).name,
                        expected_binary.get(slug, "hybridafd-server"),
                    )

                    ns = parser.parse_args(
                        [
                            "serve",
                            "--model",
                            slug,
                            "--weights",
                            "/tmp/nonexistent-weights-cap-test",
                            "--local-layers",
                            str(model.get("min_local_layers", 0)),
                            "--worker",
                            "127.0.0.1",
                            "--skip-worker-probe",
                            "--dry-run",
                        ]
                    )
                    gpu = (
                        fake_gpu_2
                        if caps.get("default_gpus", 1) == 2
                        else {**fake_gpu_1, "total_vram_gib": max(96.0, float(model.get("min_rtx_gib") or 96.0) + 64.0)}
                    )
                    res = run_serve_cmd(ns, catalog=cat, gpu_probe_fn=lambda g=gpu: g)
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["gpus"], 2 if slug == "deepseek-v41-flash" else 1)
                    exp_port = 29951 if slug == "minimax-m3-nvfp4" else DEFAULT_WORKER_PORT
                    self.assertEqual(res["worker"], f"127.0.0.1:{exp_port}")

                    if slug in expected_tuning_slugs:
                        self.assertIn("sm_120_mxfp4.json", res["env"].get("HYBRIDAFD_TUNING_JSON", ""))
                    else:
                        self.assertNotIn("HYBRIDAFD_TUNING_JSON", res["env"])

                    if slug == "deepseek-v41-flash":
                        self.assertIsNotNone(res["stats_port"])
                        self.assertIn("AFD_PEER_HOST", res["env"])
                        self.assertEqual(res["env"]["AFD_ENGRAM_OFFLOAD"], "auto")
                        self.assertEqual(res["dspark_block"], 7)
                        self.assertEqual(res["dspark_policy"], "adaptive")
                        self.assertIn("telemetry sidecar", format_serve_human(res))
                        self.assertEqual(
                            resolve_coordinator_binary(model, rank1=True).name,
                            "hybridafd-dsv41-rank1",
                        )
                    elif slug == "ergo-1.1t-mxfp4":
                        self.assertIsNone(res["stats_port"])
                        self.assertIn("AFD_PEER_HOST", res["env"])
                        self.assertEqual(res["env"]["AFD_DSPARK_BLOCK"], "8")
                        self.assertEqual(res["env"]["AFD_DSPARK_POLICY"], "adaptive")
                        self.assertEqual(res["dspark_block"], 8)
                        self.assertEqual(res["dspark_policy"], "adaptive")
                    else:
                        self.assertIsNone(res["stats_port"])
                        self.assertIn("TF_AFD_REMOTE", res["env"])

                    if slug == "minimax-m3-nvfp4":
                        self.assertEqual(res["env"]["TF_MINIMAX_HOST_SNAPS"], "1")
                    if slug.startswith("inkling2-"):
                        self.assertEqual(res["env"]["TF_INKLING2_HOST_SNAPS"], "1")
                        self.assertEqual(res["env"]["TF_AFD_ALLOW_REMOTE_MXFP8"], "1")
                    if slug in ("qwen4-35b-fp8", "qwen4-35b-bf16"):
                        self.assertEqual(res["env"]["AFD_WORKER"], f"127.0.0.1:{DEFAULT_WORKER_PORT}")
                        self.assertEqual(res["env"]["AFD_PLE_OFFLOAD"], "auto")
                    if slug == "hy4-flash-fp8":
                        self.assertEqual(res["env"]["AFD_ENGRAM_OFFLOAD"], "auto")
                    for ek, ev in (caps.get("default_env") or {}).items():
                        self.assertEqual(res["env"].get(ek), ev)

                    # Single-GPU-only models reject --gpus 2 cleanly
                    if slug in single_gpu_slugs or caps.get("max_gpus") == 1:
                        ns_tp2 = parser.parse_args(
                            [
                                "serve",
                                "--model",
                                slug,
                                "--weights",
                                "/tmp/nonexistent-weights-cap-test",
                                "--local-layers",
                                str(model.get("min_local_layers", 0)),
                                "--gpus",
                                "2",
                                "--worker",
                                "127.0.0.1:29950",
                                "--skip-worker-probe",
                                "--dry-run",
                            ]
                        )
                        with self.assertRaises(HybridAFDError) as err_tp2:
                            run_serve_cmd(ns_tp2, catalog=cat, gpu_probe_fn=lambda: fake_gpu_2)
                        self.assertEqual(err_tp2.exception.code, "ERR_INVALID_ARGS")

    def test_nemotron_nvfp4_vs_bf16_and_multirank_env_capabilities(self) -> None:
        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.models}
        parser = build_parser()
        fake_gpu_2 = {
            "driver_ok": True,
            "gpus": 2,
            "total_vram_gib": 192.0,
            "arch": "sm_120",
            "names": ["RTX PRO 6000", "RTX PRO 6000"],
            "link_gbps": 100.0,
        }

        # Nemotron NVFP4 supports asymmetric --rank1-local-layers + TF_NEMOTRON_* multi-rank env
        if "nemotron-3-super-120b-nvfp4" in active_slugs:
            ns_nv = parser.parse_args(
                [
                    "serve",
                    "--model",
                    "nemotron-3-super-120b-nvfp4",
                    "--weights",
                    "/tmp/nonexistent-nemo-nvfp4",
                    "--local-layers",
                    "20",
                    "--rank1-local-layers",
                    "40",
                    "--gpus",
                    "2",
                    "--worker",
                    "127.0.0.1:29950",
                    "--skip-worker-probe",
                    "--dry-run",
                ]
            )
            res_nv = run_serve_cmd(ns_nv, catalog=cat, gpu_probe_fn=lambda: fake_gpu_2)
            self.assertTrue(res_nv["ok"] and res_nv["multi_rank"])
            self.assertEqual(res_nv["env"]["TF_NEMOTRON_WORLD"], "2")
            self.assertEqual(res_nv["env"]["TF_AFD_RANK1_LOCAL_LAYERS"], "40")
            self.assertEqual(res_nv["rank0_env"]["TF_NEMOTRON_RANK"], "0")
            self.assertEqual(res_nv["rank1_env"]["TF_NEMOTRON_RANK"], "1")

        # MiniMax-M3 uses TF_MINIMAX_* rank prefix
        if "minimax-m3-nvfp4" in active_slugs:
            ns_mm = parser.parse_args(
                [
                    "serve",
                    "--model",
                    "minimax-m3-nvfp4",
                    "--weights",
                    "/tmp/nonexistent-mm3",
                    "--local-layers",
                    "20",
                    "--gpus",
                    "2",
                    "--worker",
                    "127.0.0.1",
                    "--skip-worker-probe",
                    "--dry-run",
                ]
            )
            res_mm = run_serve_cmd(ns_mm, catalog=cat, gpu_probe_fn=lambda: fake_gpu_2)
            self.assertTrue(res_mm["ok"] and res_mm["multi_rank"])
            self.assertEqual(res_mm["worker"], "127.0.0.1:29951")
            self.assertEqual(res_mm["env"]["TF_MINIMAX_WORLD"], "2")
            self.assertEqual(res_mm["rank0_env"]["TF_MINIMAX_RANK"], "0")
            self.assertEqual(res_mm["rank1_env"]["TF_MINIMAX_RANK"], "1")

    def test_offload_drafter_nodrafts_and_synthetic_model_fallbacks(self) -> None:
        from cli.serve_cmd import (
            AFD_WIRE_MAGIC,
            AFD_WIRE_MAGIC_AFFINE,
            AFD_WIRE_MAGIC_EP_EXT,
            _model_caps,
            _wire_magic_for_model,
            resolve_coordinator_binary,
        )

        cat = Catalog.load()
        active_slugs = {m["slug"] for m in cat.models}
        parser = build_parser()
        fake_gpu_1 = {
            "driver_ok": True,
            "gpus": 1,
            "total_vram_gib": 96.0,
            "arch": "sm_120",
            "names": ["RTX PRO 6000"],
            "link_gbps": 100.0,
        }
        fake_gpu_2 = {
            "driver_ok": True,
            "gpus": 2,
            "total_vram_gib": 192.0,
            "arch": "sm_120",
            "names": ["RTX PRO 6000", "RTX PRO 6000"],
            "link_gbps": 100.0,
        }

        # Hy4 Engram mode env + --no-drafts TF_HY4_DFLY=0 + lock offload_mode does NOT leak onto hy4
        if "hy4-flash-fp8" in active_slugs:
            ns_hy4 = parser.parse_args(
                [
                    "serve",
                    "--model",
                    "hy4-flash-fp8",
                    "--weights",
                    "/tmp/nonexistent-hy4",
                    "--local-layers",
                    "4",
                    "--engram-offload",
                    "nvme",
                    "--no-drafts",
                    "--worker",
                    "127.0.0.1:29950",
                    "--skip-worker-probe",
                    "--dry-run",
                ]
            )
            res_hy4 = run_serve_cmd(ns_hy4, catalog=cat, gpu_probe_fn=lambda: fake_gpu_1)
            self.assertEqual(res_hy4["env"]["AFD_ENGRAM_OFFLOAD"], "nvme")
            self.assertEqual(res_hy4["env"]["TF_HY4_ENGRAM_MODE"], "nvme")
            self.assertEqual(res_hy4["env"]["TF_HY4_DFLY"], "0")
            self.assertEqual(res_hy4["env"]["TF_AFD_NO_MTP"], "1")

            with tempfile.TemporaryDirectory() as td:
                lock_p = Path(td) / "hy4.lock.json"
                lock_p.write_text(json.dumps({
                    "schema": "hybridafd.placement_plan.v1",
                    "adapter_config": {
                        "model_slug": "hy4-flash-fp8",
                        "local_layers": 4,
                        "offload_mode": "rtx_ram",
                    },
                }), encoding="utf-8")
                ns_hy4_lock = parser.parse_args(
                    [
                        "serve",
                        "--lock",
                        str(lock_p),
                        "--weights",
                        "/tmp/nonexistent-hy4",
                        "--worker",
                        "127.0.0.1:29950",
                        "--skip-worker-probe",
                        "--dry-run",
                    ]
                )
                res_hy4_lock = run_serve_cmd(ns_hy4_lock, catalog=cat, gpu_probe_fn=lambda: fake_gpu_1)
                self.assertEqual(res_hy4_lock["env"]["AFD_ENGRAM_OFFLOAD"], "auto")
                self.assertNotIn("TF_HY4_ENGRAM_MODE", res_hy4_lock["env"])

        # DeepSeek-V4.1 DOES inherit offload_mode from --lock
        if "deepseek-v41-flash" in active_slugs:
            with tempfile.TemporaryDirectory() as td:
                lock_p = Path(td) / "dsv41.lock.json"
                lock_p.write_text(json.dumps({
                    "schema": "hybridafd.placement_plan.v1",
                    "adapter_config": {
                        "model_slug": "deepseek-v41-flash",
                        "local_layers": 10,
                        "offload_mode": "rtx_ram",
                    },
                }), encoding="utf-8")
                ns_ds_lock = parser.parse_args(
                    [
                        "serve",
                        "--lock",
                        str(lock_p),
                        "--weights",
                        "/tmp/nonexistent-dsv41",
                        "--worker",
                        "127.0.0.1:29950",
                        "--skip-worker-probe",
                        "--dry-run",
                    ]
                )
                res_ds_lock = run_serve_cmd(ns_ds_lock, catalog=cat, gpu_probe_fn=lambda: fake_gpu_2)
                self.assertEqual(res_ds_lock["env"]["AFD_ENGRAM_OFFLOAD"], "rtx_ram")

        # Ergo drafter_dir_env -> ERGO_DSPARK_DIR
        if "ergo-1.1t-mxfp4" in active_slugs:
            ns_ergo = parser.parse_args(
                [
                    "serve",
                    "--model",
                    "ergo-1.1t-mxfp4",
                    "--weights",
                    "/tmp/nonexistent-ergo",
                    "--local-layers",
                    "1",
                    "--drafter",
                    "/tmp/nonexistent-ergo-dspark",
                    "--worker",
                    "127.0.0.1:29950",
                    "--skip-worker-probe",
                    "--dry-run",
                ]
            )
            res_ergo = run_serve_cmd(ns_ergo, catalog=cat, gpu_probe_fn=lambda: fake_gpu_1)
            self.assertEqual(res_ergo["env"]["ERGO_DSPARK_DIR"], "/tmp/nonexistent-ergo-dspark")

        # Inkling2 auto_drafter_file attaches mtp.safetensors when present
        if "inkling2-mini-nvfp4" in active_slugs:
            with tempfile.TemporaryDirectory() as td:
                wdir = Path(td)
                (wdir / "config.json").write_text('{"model_type":"inkling2"}', encoding="utf-8")
                (wdir / "mtp.safetensors").write_bytes(b"stub")
                (wdir / "model-00001-of-00001.safetensors").write_bytes(b"stub")
                ns_ink = parser.parse_args(
                    [
                        "serve",
                        "--model",
                        "inkling2-mini-nvfp4",
                        "--weights",
                        str(wdir),
                        "--local-layer-mask",
                        "6-17,20-23",
                        "--worker",
                        "127.0.0.1:29950",
                        "--skip-worker-probe",
                        "--dry-run",
                    ]
                )
                res_ink = run_serve_cmd(ns_ink, catalog=cat, gpu_probe_fn=lambda: fake_gpu_1)
                self.assertIn("--drafter", res_ink["command"])
                self.assertEqual(res_ink["command"][res_ink["command"].index("--drafter") + 1], str(wdir))

        # Capability schema validation fails closed on typo'd key or wrong type
        with self.assertRaises(HybridAFDError) as err_typo:
            _model_caps({"slug": "bad-typo", "capabilities": {"cuda_tuning_qunat": "mxfp4"}})
        self.assertEqual(err_typo.exception.code, "ERR_CONFIG_NOT_FOUND")
        with self.assertRaises(HybridAFDError) as err_type:
            _model_caps({"slug": "bad-type", "capabilities": {"max_gpus": True}})
        self.assertEqual(err_type.exception.code, "ERR_CONFIG_NOT_FOUND")
        with self.assertRaises(HybridAFDError) as err_magic:
            _model_caps({"slug": "bad-magic", "capabilities": {"wire_magic": "AFD9"}})
        self.assertEqual(err_magic.exception.code, "ERR_CONFIG_NOT_FOUND")

        # Minimal synthetic catalog dict WITHOUT capabilities still works via fallbacks
        base_q = cat.models[0]["quant_family"]
        base_fam = cat.models[0].get("model_family", "deepseek_v41")
        synthetic_base = {
            "slug": "synthetic-test-model",
            "name": "Synthetic Test Model",
            "upstream_repo": "example/synthetic",
            "quant": base_q.upper(),
            "quant_family": base_q,
            "fp4_mode": base_q,
            "metal_worker": "hybridafd-metal-mxfp4",
            "cuda_targets": ["sm_120", "sm_121"],
            "layers": 8,
            "total_gib": 20.0,
            "per_layer_gib": 1.5,
            "base_coord_gib": 4.0,
            "placement_policy": "prefix",
            "shard_layout": "per_layer",
            "min_rtx_gib": 16.0,
            "min_mac_gib": 24.0,
            "golden_shas": {"p": "0123456789abcdef"},
            "measured_receipts": ["benchmarks/receipts/example.json"],
            "model_family": base_fam,
        }
        self.assertEqual(_wire_magic_for_model({**synthetic_base, "quant_family": "fp8"}), AFD_WIRE_MAGIC_EP_EXT)
        self.assertEqual(_wire_magic_for_model({**synthetic_base, "quant_family": "affine8"}), AFD_WIRE_MAGIC_AFFINE)
        self.assertEqual(_wire_magic_for_model({**synthetic_base, "quant_family": "mxfp4"}), AFD_WIRE_MAGIC)
        self.assertEqual(resolve_coordinator_binary(synthetic_base).name, "hybridafd-server")

        synth_cat_data = json.loads(json.dumps(cat.data))
        synth_cat_data["models"].append(synthetic_base)
        synth_cat = Catalog(synth_cat_data)
        ns_syn = parser.parse_args(
            [
                "serve",
                "--model",
                "synthetic-test-model",
                "--weights",
                "/tmp/nonexistent-synthetic",
                "--local-layers",
                "2",
                "--worker",
                "127.0.0.1:29950",
                "--skip-worker-probe",
                "--dry-run",
            ]
        )
        res_syn = run_serve_cmd(ns_syn, catalog=synth_cat, gpu_probe_fn=lambda: fake_gpu_1)
        self.assertTrue(res_syn["ok"])
        self.assertEqual(res_syn["gpus"], 1)
        self.assertEqual(res_syn["env"]["TF_AFD_REMOTE"], "127.0.0.1:29950")
        self.assertNotIn("HYBRIDAFD_TUNING_JSON", res_syn["env"])

    def test_serve_cmd_has_no_hardcoded_slug_branches_and_cuda_defaults_read_catalog(self) -> None:
        from tools.affected_benchmarks import _cuda_table_defaults, load_catalog_data

        serve_src = (REPO_ROOT / "cli" / "serve_cmd.py").read_text(encoding="utf-8")
        # Guard against reintroducing per-slug branches in cli/serve_cmd.py
        self.assertNotRegex(serve_src, r'\bslug\s*(?:==|!=|\bin\b|\bnot\s+in\b)')
        self.assertNotRegex(serve_src, r'\bslug\.startswith\(')
        self.assertNotRegex(serve_src, r'model\["slug"\]\s*(?:==|!=|\bin\b)')

        defaults = _cuda_table_defaults(REPO_ROOT, "", catalog_data=load_catalog_data())
        self.assertEqual(defaults, {"tuning/sm_120_mxfp4.json", "tuning/sm_121_mxfp4.json"})


if __name__ == "__main__":
    unittest.main()
