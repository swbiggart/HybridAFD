# SPDX-License-Identifier: Apache-2.0
"""Cross-quant identity checks and fail-closed launch policy."""
from __future__ import annotations

import hashlib
import struct
from unittest import mock
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from cli import expert_contract as contract, serve_cmd
from cli.errors import HybridAFDError
from cli.serve_cmd import run_serve_cmd
from cli.worker_cmd import run_worker_cmd


def _qwen4_cfg(*, fp8: bool = False) -> dict:
    cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_act": "silu",
            "dtype": "bfloat16",
            "vocab_size": 248320,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
        },
    }
    if fp8:
        cfg["quantization_config"] = {
            "quant_method": "fp8", "weight_block_size": [128, 128],
            "activation_scheme": "dynamic", "weight_per_tensor": False, "act_per_tensor": False,
        }
    return cfg


def _make_qwen4_dir(tmp: Path, *, fp8: bool = False) -> Path:
    d = tmp / ("qwen4_fp8" if fp8 else "qwen4_bf16")
    d.mkdir(parents=True, exist_ok=True)
    cfg = _qwen4_cfg(fp8=fp8)
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "tokenizer.json").write_bytes(b'{"vocab":{}}')
    shard = "model-00001-of-00001.safetensors"
    gates = {f"model.language_model.layers.{i}.mlp.gate.weight": {
        "dtype": "BF16", "shape": [256, 2048], "data_offsets": [i << 20, (i + 1) << 20],
    } for i in range(40)}
    header = json.dumps(gates).encode()
    with (d / shard).open("wb") as f:
        f.write(struct.pack("<Q", len(header)) + header)
        f.truncate(8 + len(header) + (40 << 20))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: shard for k in gates}}))
    return d


def _glm_cfg(*, nvfp4: bool) -> dict:
    text = dict(model_type="glm5_next_text", hidden_act="silu", dtype="bfloat16", num_hidden_layers=45,
                n_routed_experts=288, num_experts_per_tok=8, hidden_size=4096, moe_intermediate_size=2048,
                vocab_size=154880, first_k_dense_replace=3, n_group=1, topk_group=1, norm_topk_prob=True,
                scoring_func="sigmoid", topk_method="noaux_tc", routed_scaling_factor=2.5, swiglu_limit=10.0,
                mlp_layer_types=["dense"] * 3 + ["sparse"] * 42,
                layer_types=["deepseek_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(45)])
    fmt = (dict(quant_method="modelopt", quant_algo="NVFP4") if nvfp4 else
           dict(quant_method="fp8", fmt="e4m3", weight_block_size=[128, 128], activation_scheme="dynamic"))
    return dict(model_type="glm5_next", architectures=["Glm5NextForConditionalGeneration"],
                text_config=text, quantization_config=fmt)


def _make_glm_dir(tmp: Path, *, nvfp4: bool) -> Path:
    d = tmp / ("glm_nvfp4" if nvfp4 else "glm_fp8")
    d.mkdir()
    (d / "config.json").write_text(json.dumps(_glm_cfg(nvfp4=nvfp4)))
    (d / "tokenizer.json").write_bytes(b'{"version":1}')
    shard = "model-00001-of-00001.safetensors"
    gates = {}
    offset = 0
    for layer in range(3, 45):
        prefix = f"model.language_model.layers.{layer}.mlp.gate."
        for name, dt, shape, size in (("weight", "BF16", [288, 4096], 288 * 4096 * 2),
                                      ("e_score_correction_bias", "F32", [288], 288 * 4)):
            gates[prefix + name] = dict(dtype=dt, shape=shape, data_offsets=[offset, offset + size])
            offset += size
    header = json.dumps(gates).encode()
    with (d / shard).open("wb") as f:
        f.write(struct.pack("<Q", len(header)) + header)
        f.truncate(8 + len(header) + offset)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: shard for k in gates}}))
    return d


def _glm_probe(*args, **kwargs):
    result = _fake_probe(1)(*args, **kwargs)
    digest = hashlib.sha256()
    contract.hash_quant_invariant_config(_glm_cfg(nvfp4=True), digest)
    digest.update(b"routers\n")
    w_zero = bytes(288 * 4096 * 2)
    b_zero = bytes(288 * 4)
    for layer in range(3, 45):
        digest.update(struct.pack("<I", layer))
        digest.update(struct.pack("<BQQ", 1, 288, 4096))
        digest.update(w_zero)
        digest.update(struct.pack("<BBQ", 1, 2, 288))
        digest.update(b_zero)
    proof = contract.EVIDENCE.pack(
        1, 2, 1, 1, 154880, 16, 0x40200000, 2, (1 << 45) - 8, 0,
        hashlib.sha256(b'{"version":1}').digest(), digest.digest())
    result["model_info"].update(hidden_dim=4096, inter_dim=2048, num_experts=288, total_layers=45,
                                expert_contract=contract.decode(proof))
    return result


def _fake_gpu() -> dict:
    return {
        "driver_ok": True,
        "gpu_count": 1,
        "gpus": 1,
        "vram_gib": 96.0,
        "total_vram_gib": 96.0,
        "compute_cap": "12.0",
        "arch": "sm_120",
        "name": "NVIDIA RTX PRO 6000",
        "names": ["NVIDIA RTX PRO 6000"],
        "link_gbps": 100.0,
        "wsl2": False,
    }


def _evidence(quant: int) -> bytes:
    h = hashlib.sha256()
    contract.hash_quant_invariant_config(_qwen4_cfg(fp8=(quant == 2)), h)
    h.update(b"routers\n")
    w_zero = bytes(1 << 20)
    for layer in range(40):
        h.update(struct.pack("<I", layer))
        h.update(struct.pack("<BQQ", 1, 256, 2048))
        h.update(w_zero)
        h.update(b"\x00")
    return contract.EVIDENCE.pack(
        1, 1, quant, 1, 248320, 16, 0x3F800000, 1, (1 << 40) - 1, 0,
        hashlib.sha256(b'{"vocab":{}}').digest(), h.digest())


def _fake_probe(fp4_mode: int):
    def _fn(host: str, port: int, *, magic: int, token=None, timeout_s: float = 5.0, allow_probe_only: bool = False):
        return {
            "reachable": True,
            "wire_version": 1,
            "rtt_ms": 0.12,
            "rtt_min_ms": 0.10,
            "model_info": {
                "hidden_dim": 2048,
                "inter_dim": 512,
                "num_experts": 256,
                "topk": 8,
                "total_layers": 40,
                "fp4_mode": fp4_mode,
                "cap_flags": 0x1F | serve_cmd.AFD_CAP_EXPERT_CONTRACT,
                "expert_contract": contract.decode(_evidence(fp4_mode)),
                "wire_version": 1,
                "probe_only": False,
            },
        }
    return _fn


def _base_args(weights: Path, *, remote_quant=None, standalone: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        model="qwen4-35b-bf16",
        weights=str(weights),
        worker=None if standalone else "127.0.0.1:29950",
        worker_peer1=None,
        local_layers=20,
        rank1_local_layers=None,
        local_layer_mask=None,
        gpus=1,
        host="127.0.0.1",
        port=28130,
        token="test-token",
        api_key=None,
        unsafe_no_auth=False,
        binary=None,
        skip_worker_probe=False,
        dry_run=True,
        strict=False,
        strict_silicon=False,
        json=True,
        no_drafts=False,
        drafter=None,
        context=None,
        parallel=None,
        ple_offload="rtx_ram",
        engram_offload=None,
        remote_quant=remote_quant,
        standalone=standalone,
        link_topology=None,
        tp_rank=None,
        tp_master=None,
        tp_port=None,
        nic0_iface=None,
        nic0_src_ip=None,
        nic1_iface=None,
        nic1_src_ip=None,
        dspark_block=None,
        dspark_policy=None,
        dspark_min_k=None,
    )


class TestDualQuantContract(unittest.TestCase):
    def test_homogeneous_bf16_passes_and_unsets_remote_quant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_qwen4_dir(Path(td), fp8=False)
            res = run_serve_cmd(
                _base_args(wdir, remote_quant=None),
                gpu_probe_fn=_fake_gpu,
                worker_probe_fn=_fake_probe(3),  # BF16
            )
            self.assertTrue(res["ok"])
            self.assertFalse(res["dual_quant"])
            self.assertFalse(res["experimental"])
            self.assertEqual(res["remote_quant"], "bf16")
            self.assertNotIn("AFD_REMOTE_QUANT", res["env"])
            self.assertIn("AFD_REMOTE_QUANT", res["env_unset"])

    def test_silent_precision_downgrade_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_qwen4_dir(Path(td), fp8=False)
            with self.assertRaises(HybridAFDError) as ctx:
                run_serve_cmd(
                    _base_args(wdir, remote_quant=None),
                    gpu_probe_fn=_fake_gpu,
                    worker_probe_fn=_fake_probe(2),  # FP8 worker without opt-in!
                )
            self.assertEqual(ctx.exception.code, "ERR_WORKER_UNREACHABLE")
            self.assertIn("Refusing silent precision change", ctx.exception.message)
            self.assertIn("--remote-quant fp8", ctx.exception.fix or "")

    def test_explicit_opt_in_bf16_cuda_fp8_mac_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_qwen4_dir(Path(td), fp8=False)
            from cli.main import build_parser
            opts = build_parser().parse_args(["serve", "--weights", str(wdir), "--no-thinking"])
            args = _base_args(wdir, remote_quant="fp8")
            args.no_thinking = opts.no_thinking
            res = run_serve_cmd(
                args,
                gpu_probe_fn=_fake_gpu,
                worker_probe_fn=_fake_probe(2),  # FP8 worker with explicit opt-in
            )
            self.assertTrue(res["ok"])
            self.assertIn("--no-thinking", res["command"])
            self.assertTrue(res["dual_quant"])
            self.assertTrue(res["experimental"])
            self.assertEqual(res["local_quant"], "bf16")
            self.assertEqual(res["remote_quant"], "fp8")
            self.assertEqual(res["env"]["AFD_REMOTE_QUANT"], "fp8")
            self.assertNotIn("AFD_REMOTE_QUANT", res["env_unset"])
            dq_checks = [c for c in res["checks"] if c["check"] == "dual_quant"]
            self.assertEqual(len(dq_checks), 1)
            self.assertEqual(dq_checks[0]["status"], "PASS")

    def test_explicit_opt_in_wrong_worker_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_qwen4_dir(Path(td), fp8=False)
            with self.assertRaises(HybridAFDError) as ctx:
                run_serve_cmd(
                    _base_args(wdir, remote_quant="fp8"),
                    gpu_probe_fn=_fake_gpu,
                    worker_probe_fn=_fake_probe(3),  # BF16 worker when fp8 was requested
                )
            self.assertEqual(ctx.exception.code, "ERR_WORKER_UNREACHABLE")

    def test_probe_response_is_framed_and_bounded(self):
        magic = serve_cmd.AFD_WIRE_MAGIC_EP_EXT

        def response(op: int, seq: int, data: bytes = b"") -> bytes:
            return struct.pack(serve_cmd.HDR_FMT, magic, op, 0, seq, len(data)) + data

        hello = response(serve_cmd.AFD_OP_HELLO, 1, struct.pack("<2I", 0, 1))
        model = response(serve_cmd.AFD_OP_MODEL_INFO, 2, struct.pack("<8I", 2048, 512, 256, 8, 40, 2, 0x208, 1))
        ping = b"".join(response(serve_cmd.AFD_OP_PING, n) for n in (3, 4, 5))
        prefix = hello + model + ping
        proof = response(11, 6, _evidence(2))

        def probe(payload: bytes):
            stream = bytearray(payload)

            def take(n):
                self.assertLessEqual(n, 112)
                n = min(n, 3)  # split every response header and body
                part = bytes(stream[:n])
                del stream[:n]
                return part

            sock = mock.Mock()
            sock.recv.side_effect = take
            with mock.patch("cli.serve_cmd.socket.create_connection", return_value=sock):
                return serve_cmd.probe_worker_tcp("127.0.0.1", 29950, magic=magic)

        result = probe(prefix + proof)
        self.assertEqual(result["model_info"]["expert_contract"]["architecture"], 1)
        for invalid in (prefix + response(11, 6, b"x"), prefix + response(11, 7, _evidence(2)),
                        prefix + struct.pack(serve_cmd.HDR_FMT, magic, 11, 0, 6, 0xFFFFFFFF),
                        hello + struct.pack(serve_cmd.HDR_FMT, magic, 6, 0, 2, 0xFFFFFFFF),
                        hello + model + response(serve_cmd.AFD_OP_PING, 9)):
            with self.assertRaises(HybridAFDError):
                probe(invalid)

    def test_unsafe_opt_ins_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_qwen4_dir(Path(td))
            for remote, skip in (("mxfp4", False), ("nvfp4", False), ("fp8", True)):
                args = _base_args(d, remote_quant=remote)
                args.skip_worker_probe = skip
                with self.subTest(quant=remote, skip=skip), self.assertRaises(HybridAFDError) as ctx:
                    run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_fake_probe(2))
                self.assertEqual(ctx.exception.code, "ERR_INVALID_ARGS")

    def test_reverse_pair_and_metadata_mutations(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_qwen4_dir(Path(td), fp8=True)
            args = _base_args(d, remote_quant="bf16")
            args.model = "qwen4-35b-fp8"
            result = run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_fake_probe(3))
            self.assertTrue(result["experimental"])
            self.assertEqual((result["local_quant"], result["remote_quant"]), ("fp8", "bf16"))
            cfg = d / "config.json"
            original = cfg.read_bytes()
            for owner, name, val, exp_code in (
                ("text_config", "expert_order", [1, 0], "ERR_WEIGHTS_MISMATCH"),
                ("text_config", "vocab_size", 1, "ERR_WORKER_UNREACHABLE"),
                ("text_config", "routed_scaling_factor", 0.5, "ERR_WORKER_UNREACHABLE"),
                ("text_config", "layer_types", ["linear_attention"] * 40, "ERR_WORKER_UNREACHABLE"),
                ("quantization_config", "weight_block_size", [64, 128], "ERR_WEIGHTS_MISMATCH"),
                ("quantization_config", "version", 2, "ERR_WEIGHTS_MISMATCH"),
            ):
                bad = json.loads(original)
                bad[owner][name] = val
                cfg.write_text(json.dumps(bad))
                with self.subTest(field=name), self.assertRaises(HybridAFDError) as ctx:
                    run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_fake_probe(3))
                self.assertEqual(ctx.exception.code, exp_code)
            cfg.write_bytes(original)
            with next(d.glob("*.safetensors")).open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\x01")
            with self.assertRaisesRegex(HybridAFDError, "routers_sha256"):
                run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_fake_probe(3))

    def test_malformed_worker_geometry_or_identity_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_qwen4_dir(Path(td))
            args = _base_args(d, remote_quant="fp8")
            for key, val in (("hidden_dim", 2047), ("inter_dim", 513), ("num_experts", 255),
                             ("topk", 7), ("total_layers", 39), ("wire_version", 0),
                             ("cap_flags", 0), ("fp4_mode", None), ("expert_contract", {})):
                row = _fake_probe(2)("localhost", 0, magic=0)
                row["model_info"][key] = val
                with self.subTest(key=key), self.assertRaises(HybridAFDError):
                    run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=lambda *a, **k: row)
            for key in contract.decode(_evidence(2)):
                row = _fake_probe(2)("localhost", 0, magic=0)
                value = row["model_info"]["expert_contract"][key]
                row["model_info"]["expert_contract"][key] = "0" * 64 if isinstance(value, str) else value + 1
                with self.subTest(key=key), self.assertRaisesRegex(HybridAFDError, key):
                    run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=lambda *a, **k: row)

    def test_glm_routing_bias_and_layer_mask(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_glm_dir(Path(td), nvfp4=False)
            args = _base_args(d, remote_quant="nvfp4")
            args.model, args.local_layers, args.ple_offload = "glm-5.3-flash-fp8", 12, None
            good = run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_glm_probe)
            self.assertEqual(good["env"]["AFD_REMOTE_QUANT"], "nvfp4")
            self.assertEqual(good["env"]["TF_AFD_FP8_WIRE"], "0")
            self.assertTrue(good["experimental"] and good["dual_quant"])
            self.assertEqual((good["local_quant"], good["remote_quant"]), ("fp8", "nvfp4"))
            self.assertIn("TF_AFD_LOCAL_MASK", good["env_unset"])
            info = _glm_probe("127.0.0.1", 29950, magic=0)
            for mask in ((1 << 45) - 1, (1 << 45) - (1 << 13), (1 << 46) - 8):
                info["model_info"]["expert_contract"]["mask_lo"] = mask
                with self.subTest(mask=mask), self.assertRaisesRegex(HybridAFDError, "mask_lo"):
                    run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=mock.Mock(return_value=info))
            args.local_layer_mask = "0-7,11"
            with self.assertRaisesRegex(HybridAFDError, "--local-layer-mask"):
                run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_glm_probe)
            args.local_layer_mask = None
            with next(d.glob("*.safetensors")).open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"X")
            with self.assertRaisesRegex(HybridAFDError, "routers_sha256"):
                run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_glm_probe)

    def test_glm_worker_is_explicit_and_uses_real_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_glm_dir(Path(td), nvfp4=True)
            args = _base_args(d, remote_quant="nvfp4")
            args.model, args.local_layers, args.direct_hf = "glm-5.3-flash-fp8", 12, True
            args.bind = "127.0.0.1"
            good = run_worker_cmd(args, mac_probe_fn=lambda: {})
            self.assertIn("--remote-quant nvfp4", good["gpu_serve_command"])
            self.assertEqual(good["command"][good["command"].index("--fp4-mode") + 1], "nvfp4")
            self.assertTrue(good["experimental"] and good["dual_quant"])
            for key, value in (("direct_hf", False), ("ep_world", 2), ("probe_only", True),
                               ("model", "hy4-flash-fp8"), ("unsafe_no_auth", True)):
                invalid = SimpleNamespace(**{**vars(args), key: value})
                with self.subTest(key=key), self.assertRaises(HybridAFDError):
                    run_worker_cmd(invalid, mac_probe_fn=lambda: {})
            cfg = d / "config.json"
            original = json.loads(cfg.read_bytes())
            for key, value in (("layer_map", [1, 0]), ("num_experts_per_tok", 7), ("routed_scaling_factor", 0)):
                wrong = {**original, "text_config": {**original["text_config"], key: value}}
                cfg.write_text(json.dumps(wrong))
                with self.subTest(worker_key=key), self.assertRaises(HybridAFDError) as err:
                    run_worker_cmd(args, mac_probe_fn=lambda: {})
                self.assertEqual(err.exception.code, "ERR_WEIGHTS_MISMATCH")
            # Quant-invariant routing/geometry drift between peers fails closed at serve<->worker handshake
            d_fp8 = _make_glm_dir(Path(td), nvfp4=False)
            s_args = _base_args(d_fp8, remote_quant="nvfp4")
            s_args.model, s_args.local_layers, s_args.ple_offload = "glm-5.3-flash-fp8", 12, None
            s_cfg = d_fp8 / "config.json"
            s_orig = json.loads(s_cfg.read_bytes())
            for key, value in (("routed_scaling_factor", 1), ("topk_method", "group_limited"), ("swiglu_limit", 12)):
                wrong = {**s_orig, "text_config": {**s_orig["text_config"], key: value}}
                s_cfg.write_text(json.dumps(wrong))
                with self.subTest(peer_key=key), self.assertRaises(HybridAFDError) as err:
                    run_serve_cmd(s_args, gpu_probe_fn=_fake_gpu, worker_probe_fn=_glm_probe)
                self.assertEqual(err.exception.code, "ERR_WORKER_UNREACHABLE")

    def test_dual_requires_authenticated_rank_and_no_hidden_override(self):
        with tempfile.TemporaryDirectory() as td:
            d = _make_qwen4_dir(Path(td))
            args = _base_args(d, remote_quant="fp8")
            for key, val in (("worker_peer1", "127.0.0.1:29951"), ("skip_worker_probe", True)):
                invalid = SimpleNamespace(**{**vars(args), key: val})
                with self.subTest(key=key), self.assertRaises(HybridAFDError):
                    run_serve_cmd(invalid, gpu_probe_fn=_fake_gpu, worker_probe_fn=_fake_probe(2))
            info = _fake_probe(2)("127.0.0.1", 29950, magic=0)
            info["model_info"]["cap_flags"] &= ~serve_cmd.AFD_CAP_AUTH_REQUIRED
            with self.assertRaises(HybridAFDError):
                run_serve_cmd(args, gpu_probe_fn=_fake_gpu, worker_probe_fn=mock.Mock(return_value=info))

    def test_invalid_remote_quant_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_qwen4_dir(Path(td), fp8=False)
            with self.assertRaises(HybridAFDError) as ctx:
                run_serve_cmd(
                    _base_args(wdir, remote_quant="int4"),
                    gpu_probe_fn=_fake_gpu,
                    worker_probe_fn=_fake_probe(2),
                )
            self.assertEqual(ctx.exception.code, "ERR_INVALID_ARGS")

    def test_standalone_rejects_remote_quant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = _make_qwen4_dir(Path(td), fp8=False)
            with self.assertRaises(HybridAFDError) as ctx:
                run_serve_cmd(
                    _base_args(wdir, remote_quant="fp8", standalone=True),
                    gpu_probe_fn=_fake_gpu,
                )
            self.assertEqual(ctx.exception.code, "ERR_INVALID_ARGS")

    def test_shared_golden_vectors_match_zig_exact(self) -> None:
        """Pin exact v2 quant-invariant routers_sha256 + u128 Evidence parity with Zig expert_contract.zig."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Qwen4 BF16 <-> FP8-B128 byte-identical routers_sha256
            q_bf16 = _make_qwen4_dir(root, fp8=False)
            q_fp8 = _make_qwen4_dir(root, fp8=True)
            t1, r1, s1 = contract.identity_with_spec(q_bf16, 3)
            t2, r2, s2 = contract.identity_with_spec(q_fp8, 2)
            self.assertEqual((t1, r1, s1), (t2, r2, s2))
            self.assertEqual(s1["architecture"], 1)

            # 2. GLM FP8-B128 -> NVFP4 byte-identical routers_sha256 with e_score_correction_bias
            g_fp8 = _make_glm_dir(root, nvfp4=False)
            g_nv = _make_glm_dir(root, nvfp4=True)
            gt1, gr1, gs1 = contract.identity_with_spec(g_fp8, 2)
            gt2, gr2, gs2 = contract.identity_with_spec(g_nv, 1)
            self.assertEqual((gt1, gr1, gs1), (gt2, gr2, gs2))
            self.assertEqual(gs1["architecture"], 2)
            self.assertTrue(gs1["has_bias"])

            # 3. Synthetic 88-layer latent MoE (bit 87 in mask_hi = 1 << 23, router [4,16] != latent 8!)
            # Plus Standard MoE and Bias MoE golden vectors — ALL THREE pinned bit-for-bit against Zig expert_contract.zig!
            pat = "M" * 87 + "E"
            base_cfg = {
                "architectures": ["SyntheticLatentForCausalLM"],
                "model_type": "synthetic_latent_moe",
                "num_hidden_layers": 88,
                "hidden_size": 16,
                "moe_latent_size": 8,
                "moe_intermediate_size": 32,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "vocab_size": 1000,
                "mlp_hidden_act": "relu2",
                "routed_scaling_factor": 5.0,
                "norm_topk_prob": True,
                "n_group": 1,
                "topk_group": 1,
                "hybrid_override_pattern": pat,
            }
            variants = (
                ("bf16", 3, dict(base_cfg)),
                ("fp8_pt", 4, {**base_cfg, "quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}}),
                ("nvfp4", 1, {
                    **base_cfg,
                    "quantization_config": {
                        "quant_method": "modelopt",
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": {
                            "backbone.layers.87.mixer.experts.0.up_proj": {"quant_algo": "NVFP4", "group_size": 16}
                        },
                    },
                }),
            )
            w_bytes = bytes([0x11, 0x22] * 64)
            b_bytes = bytes([0x00, 0x00, 0x80, 0x3F] * 4)
            results = {}
            for name, qid, cfg in variants:
                vdir = root / f"latent_{name}"
                vdir.mkdir()
                (vdir / "config.json").write_text(json.dumps(cfg))
                (vdir / "tokenizer.json").write_bytes(b'{"latent":true}')
                shard = "model-00001-of-00001.safetensors"
                header_obj = {
                    "backbone.layers.87.mixer.gate.weight": {"dtype": "BF16", "shape": [4, 16], "data_offsets": [0, 128]},
                    "backbone.layers.87.mixer.gate.e_score_correction_bias": {"dtype": "F32", "shape": [4], "data_offsets": [128, 144]},
                }
                hdr = json.dumps(header_obj).encode()
                with (vdir / shard).open("wb") as f:
                    f.write(struct.pack("<Q", len(hdr)) + hdr + w_bytes + b_bytes)
                (vdir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {k: shard for k in header_obj}})
                )
                results[name] = contract.identity_with_spec(vdir, qid)

            golden_hex = "3699bf40615e6d061c854014c9d770875c9b5c25cdea31d77930c6f6337e9402"
            for name in ("bf16", "fp8_pt", "nvfp4"):
                tok, rhash, spec = results[name]
                self.assertEqual(rhash, golden_hex)
                self.assertEqual(spec["architecture"], 3)
                self.assertEqual(spec["allowed_layers"], 1 << 87)

            # Pin Standard MoE & Bias MoE golden hashes matching Zig bit-for-bit
            w_std = bytes([0x33, 0x44] * 32)
            for tag, cfg_d, layers_l, has_b, exp_hex in (
                (
                    "std_moe",
                    {"architectures": ["StandardMoeForCausalLM"], "model_type": "standard_moe",
                     "text_config": {"model_type": "standard_moe_text", "hidden_act": "silu", "vocab_size": 1000,
                                     "hidden_size": 8, "num_hidden_layers": 2, "num_experts": 4,
                                     "num_experts_per_tok": 2, "moe_intermediate_size": 16}},
                    (0, 1),
                    False,
                    "3a9deaf266d9d95a40fc76ec0ae60b01fa389b18bb25f90f1ca08678ca20f53d",
                ),
                (
                    "bias_moe",
                    {"architectures": ["BiasMoeForCausalLM"], "model_type": "bias_moe",
                     "text_config": {"model_type": "bias_moe_text", "hidden_act": "silu", "vocab_size": 2000,
                                     "hidden_size": 8, "num_hidden_layers": 3, "first_k_dense_replace": 1,
                                     "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
                                     "scoring_func": "sigmoid", "topk_method": "noaux_tc", "routed_scaling_factor": 2.5,
                                     "norm_topk_prob": True, "n_group": 1, "topk_group": 1, "swiglu_limit": 10.0}},
                    (1, 2),
                    True,
                    "ad8851210f1b67abcee08dffe7d94465ab46e45a745d2f271ccd8bca4c13e6e0",
                ),
            ):
                sdir = root / tag
                sdir.mkdir()
                (sdir / "config.json").write_text(json.dumps(cfg_d))
                (sdir / "tokenizer.json").write_bytes(b'{}')
                shard = "model-00001-of-00001.safetensors"
                hobj, payload, off = {}, bytearray(), 0
                for li in layers_l:
                    hobj[f"model.language_model.layers.{li}.mlp.gate.weight"] = {"dtype": "BF16", "shape": [4, 8], "data_offsets": [off, off + len(w_std)]}
                    payload += w_std
                    off += len(w_std)
                    if has_b:
                        hobj[f"model.language_model.layers.{li}.mlp.gate.e_score_correction_bias"] = {"dtype": "F32", "shape": [4], "data_offsets": [off, off + len(b_bytes)]}
                        payload += b_bytes
                        off += len(b_bytes)
                hdr = json.dumps(hobj).encode()
                with (sdir / shard).open("wb") as f:
                    f.write(struct.pack("<Q", len(hdr)) + hdr + bytes(payload))
                (sdir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: shard for k in hobj}}))
                _, got_hex, _ = contract.identity_with_spec(sdir, 3)
                self.assertEqual(got_hex, exp_hex, tag)

            # Reject malformed config metadata with real router tensors present (proving metadata guards fire, not missing-router!)
            for bad_idx, bad_patch in enumerate((
                {"vocab_size": True},
                {"routed_scaling_factor": "2.5"},
                {"routed_scaling_factor": 1e-50},
                {"n_routed_experts": 0, "num_experts": 4},
                {"text_config": None},
            )):
                bdir = root / f"bad_{bad_idx}_{next(iter(bad_patch))}"
                bdir.mkdir()
                (bdir / "config.json").write_text(json.dumps({**base_cfg, **bad_patch}))
                (bdir / "tokenizer.json").write_bytes(b'{"latent":true}')
                shard = "model-00001-of-00001.safetensors"
                header_obj = {
                    "backbone.layers.87.mixer.gate.weight": {"dtype": "BF16", "shape": [4, 16], "data_offsets": [0, 128]},
                    "backbone.layers.87.mixer.gate.e_score_correction_bias": {"dtype": "F32", "shape": [4], "data_offsets": [128, 144]},
                }
                hdr = json.dumps(header_obj).encode()
                with (bdir / shard).open("wb") as f:
                    f.write(struct.pack("<Q", len(hdr)) + hdr + w_bytes + b_bytes)
                (bdir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {k: shard for k in header_obj}})
                )
                with self.assertRaises(HybridAFDError) as err:
                    contract.identity_with_spec(bdir, 3)
                self.assertEqual(err.exception.code, "ERR_WEIGHTS_MISMATCH")
                self.assertNotIn("missing router", str(err.exception).lower())

            # Verify u128 mask_hi = 1 << 23 exchange for both BF16->NVFP4 and FP8_PT->NVFP4
            tok, rhash, spec = results["nvfp4"]
            proof = contract.decode(contract.EVIDENCE.pack(
                1, 3, 1, 1, 1000, 16, spec["routed_scale_bits"], 3, 0, 1 << 23,
                bytes.fromhex(tok), bytes.fromhex(rhash),
            ))
            contract.verify(root / "latent_bf16", "nemotron-3-super-120b-bf16", 3, 1, [87], proof)
            contract.verify(root / "latent_fp8_pt", "nemotron-3-super-120b-fp8", 4, 1, [87], proof)
            # Wrong local quant ID fails closed
            with self.assertRaises(HybridAFDError) as err:
                contract.identity_with_spec(root / "latent_fp8_pt", 2)  # fp8_b128 != fp8_pt
            self.assertEqual(err.exception.code, "ERR_WEIGHTS_MISMATCH")
            # Missing bit 87 in mask_hi fails closed
            bad_proof = {**proof, "mask_hi": 0, "mask_lo": 1}
            with self.assertRaisesRegex(HybridAFDError, "mask_hi"):
                contract.verify(root / "latent_bf16", "nemotron-3-super-120b-bf16", 3, 1, [87], bad_proof)
            # Non-string hybrid_override_pattern fails closed (parity with Zig)
            bad_pat_dir = root / "bad_pat"
            bad_pat_dir.mkdir()
            (bad_pat_dir / "config.json").write_text(json.dumps({**base_cfg, "hybrid_override_pattern": 123}))
            (bad_pat_dir / "tokenizer.json").write_bytes(b'{"latent":true}')
            (bad_pat_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
            with self.assertRaises(HybridAFDError) as err:
                contract.identity_with_spec(bad_pat_dir, 3)
            self.assertEqual(err.exception.code, "ERR_WEIGHTS_MISMATCH")

    def test_nemotron_bf16_nvfp4_sparse_mask_worker_and_symmetric_tp2_serve(self) -> None:
        from cli.catalog import Catalog, resolve_effective_local_layers

        cat = Catalog.load()
        try:
            m_bf16 = cat.get_model("nemotron-3-super-120b-bf16")
        except HybridAFDError:
            self.skipTest("nemotron-3-super-120b-bf16 is lab_only and absent from public catalog exports")
        moe_indices = m_bf16["architecture"]["moe_layer_indices"]
        self.assertEqual(len(moe_indices), 40)

        # Sparse mask resolution counts ONLY real MoE layers and exact GiB
        eff2 = resolve_effective_local_layers(m_bf16, None, "1,87", None)
        self.assertEqual(eff2["local_moe_layers"], 2)
        self.assertEqual(eff2["remote_moe_layers"], 38)
        self.assertEqual(eff2["local_layer_indices"], [1, 87])
        self.assertEqual(len(eff2["remote_layer_indices"]), 38)
        self.assertNotIn(87, eff2["remote_layer_indices"])
        self.assertEqual(eff2["local_moe_gib"], 10.5)

        # Combined prefix + mask canonicalizes to MoE-only indices and round-trips cleanly
        eff_mix = resolve_effective_local_layers(m_bf16, 2, "5", None)
        self.assertEqual(eff_mix["local_layer_mask"], "1,5")
        eff_rt = resolve_effective_local_layers(m_bf16, None, eff_mix["local_layer_mask"], None)
        self.assertEqual(eff_rt["local_layer_indices"], [1, 5])

        # Public NVFP4 evaluate_model preserves prefix placement spec (not MoE-ordinal mask)
        from cli.afd_adapter import _placement_spec
        self.assertEqual(_placement_spec(cat.get_model("nemotron-3-super-120b-nvfp4"), [0, 1, 2]), "prefix:3")

        # Non-MoE backbone layer in mask and mask+rank1 both fail closed
        with self.assertRaises(HybridAFDError) as err_non_moe:
            resolve_effective_local_layers(m_bf16, None, "0,2", None)
        self.assertEqual(err_non_moe.exception.code, "ERR_INVALID_ARGS")
        with self.assertRaises(HybridAFDError) as err_r1:
            resolve_effective_local_layers(cat.get_model("nemotron-3-super-120b-nvfp4"), None, "1,87", 61)
        self.assertEqual(err_r1.exception.code, "ERR_INVALID_ARGS")

        # Build minimal Nemotron BF16 + NVFP4 router-only checkpoints for worker + serve dry-runs
        pat = m_bf16["architecture"]["hybrid_override_pattern"]
        base_cfg = {
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "num_hidden_layers": 88,
            "hidden_size": 4096,
            "moe_latent_size": 1024,
            "moe_intermediate_size": 2688,
            "n_routed_experts": 512,
            "num_experts_per_tok": 22,
            "vocab_size": 131072,
            "mlp_hidden_act": "relu2",
            "routed_scaling_factor": 5.0,
            "norm_topk_prob": True,
            "n_group": 1,
            "topk_group": 1,
            "hybrid_override_pattern": pat,
        }
        nv_cfg = {
            **base_cfg,
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"backbone.layers.1.mixer.experts.0.up_proj": {"quant_algo": "NVFP4", "group_size": 16}},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = "model-00001-of-00001.safetensors"
            header_obj: dict[str, dict] = {}
            off = 0
            w_size = 512 * 4096 * 2
            b_size = 512 * 4
            for li in moe_indices:
                header_obj[f"backbone.layers.{li}.mixer.gate.weight"] = {"dtype": "BF16", "shape": [512, 4096], "data_offsets": [off, off + w_size]}
                off += w_size
                header_obj[f"backbone.layers.{li}.mixer.gate.e_score_correction_bias"] = {"dtype": "F32", "shape": [512], "data_offsets": [off, off + b_size]}
                off += b_size
            hdr = json.dumps(header_obj).encode()
            for tag, cfg_d in (("bf16", base_cfg), ("nvfp4", nv_cfg)):
                d = root / tag
                d.mkdir()
                (d / "config.json").write_text(json.dumps(cfg_d))
                (d / "tokenizer.json").write_bytes(b'{"nemotron":true}')
                with (d / shard).open("wb") as f:
                    f.write(struct.pack("<Q", len(hdr)) + hdr)
                    f.truncate(8 + len(hdr) + off)
                (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: shard for k in header_obj}}))

            tok, rhash, spec = contract.identity_with_spec(root / "nvfp4", 1)
            all_moe_mask = sum(1 << i for i in moe_indices)

            def _nemo_probe(remote_mask: int):
                proof = contract.decode(contract.EVIDENCE.pack(
                    1, 3, 1, 1, 131072, 16, spec["routed_scale_bits"], 3,
                    remote_mask & ((1 << 64) - 1), remote_mask >> 64,
                    bytes.fromhex(tok), bytes.fromhex(rhash),
                ))
                def _fn(*_a, **_kw):
                    row = _fake_probe(1)("127.0.0.1", 29950, magic=0)
                    row["model_info"].update(
                        hidden_dim=1024, inter_dim=2688, num_experts=512, topk=22, total_layers=88,
                        expert_contract=proof,
                    )
                    return row
                return _fn

            # 1) Worker dry-run on 96 GB Mac for K=2 (SIM 1x 5090 hero) and K=26 (symmetric 2x 6000)
            w_args = _base_args(root / "nvfp4", remote_quant="nvfp4")
            w_args.model = "nemotron-3-super-120b-bf16"
            w_args.local_layers = None
            w_args.local_layer_mask = "1,87"
            w_args.direct_hf = True
            w_args.bind = "127.0.0.1"
            w_res = run_worker_cmd(w_args, mac_probe_fn=lambda: {"os": "Darwin", "ram_gib": 96.0, "wired_limit_mb": 0, "swap_used_mb": 0.0})
            self.assertTrue(w_res["ok"])
            self.assertEqual(w_res["remote_layers"], 38)
            self.assertLessEqual(w_res["est_mac_gib"], 78.0)
            self.assertIn("--local-layer-mask", w_res["command"])
            self.assertIn("--remote-quant nvfp4", w_res["gpu_serve_command"])

            mask_26 = ",".join(str(i) for i in moe_indices[:26])
            w2_args = SimpleNamespace(**{**vars(w_args), "gpus": 2, "local_layer_mask": mask_26})
            w2_res = run_worker_cmd(w2_args, mac_probe_fn=lambda: {"os": "Darwin", "ram_gib": 96.0, "wired_limit_mb": 0, "swap_used_mb": 0.0})
            self.assertTrue(w2_res["ok"])
            self.assertEqual(w2_res["remote_layers"], 14)
            self.assertEqual(w2_res["gpus"], 2)

            # 2) Serve dry-run for SIM 1x 5090 (32 GiB, K=2) & symmetric 2x 6000 (192 GiB, K=26)
            s_args = _base_args(root / "bf16", remote_quant="nvfp4")
            s_args.model = "nemotron-3-super-120b-bf16"
            s_args.local_layers = None
            s_args.local_layer_mask = "1,87"
            s_args.ple_offload = None
            gpu_5090 = {**_fake_gpu(), "vram_gib": 32.0, "total_vram_gib": 32.0, "names": ["NVIDIA GeForce RTX 5090"]}
            s_res = run_serve_cmd(s_args, gpu_probe_fn=lambda: gpu_5090, worker_probe_fn=_nemo_probe(all_moe_mask & ~((1 << 1) | (1 << 87))))
            self.assertTrue(s_res["ok"] and s_res["dual_quant"])
            self.assertEqual(s_res["env"]["AFD_REMOTE_QUANT"], "nvfp4")
            self.assertEqual(s_res["env"]["TF_AFD_LOCAL_LAYER_MASK"], "1,87")

            s2_args = SimpleNamespace(**{**vars(s_args), "gpus": 2, "local_layer_mask": mask_26})
            gpu_2x6k = {**_fake_gpu(), "gpu_count": 2, "gpus": 2, "vram_gib": 96.0, "total_vram_gib": 192.0,
                        "names": ["NVIDIA RTX PRO 6000", "NVIDIA RTX PRO 6000"]}
            rem_14 = all_moe_mask & ~sum(1 << i for i in moe_indices[:26])
            s2_res = run_serve_cmd(s2_args, gpu_probe_fn=lambda: gpu_2x6k, worker_probe_fn=_nemo_probe(rem_14))
            self.assertTrue(s2_res["ok"] and s2_res["dual_quant"])
            self.assertEqual(s2_res["env"]["TF_NEMOTRON_WORLD"], "2")
            self.assertEqual(s2_res["env"]["AFD_REMOTE_QUANT"], "nvfp4")
            self.assertNotIn("TF_AFD_RANK1_LOCAL_LAYERS", s2_res["env"])

            # GLM --gpus 2 with --remote-quant still fails closed
            glm_d = _make_glm_dir(root, nvfp4=True)
            glm_w = SimpleNamespace(**{**vars(w_args), "model": "glm-5.3-flash-fp8", "weights": str(glm_d), "gpus": 2, "local_layers": 12, "local_layer_mask": None})
            with self.assertRaises(HybridAFDError) as err_glm2:
                run_worker_cmd(glm_w, mac_probe_fn=lambda: {})
            self.assertEqual(err_glm2.exception.code, "ERR_INVALID_ARGS")

            # Qwen4 FP8 -> BF16 worker charges full BF16 per-layer Mac footprint (1.5 GiB/layer, not 0.75)
            q_bf16 = _make_qwen4_dir(root, fp8=False)
            qw_args = SimpleNamespace(**{
                **vars(w_args),
                "model": "qwen4-35b-fp8",
                "weights": str(q_bf16),
                "remote_quant": "bf16",
                "local_layers": 20,
                "local_layer_mask": None,
                "gpus": 1,
            })
            qw_res = run_worker_cmd(qw_args, mac_probe_fn=lambda: {"os": "Darwin", "ram_gib": 96.0, "wired_limit_mb": 0, "swap_used_mb": 0.0})
            self.assertTrue(qw_res["ok"])
            self.assertGreaterEqual(qw_res["est_mac_gib"], 31.0)


if __name__ == "__main__":
    unittest.main()
