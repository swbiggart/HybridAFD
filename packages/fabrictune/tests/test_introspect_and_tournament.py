# SPDX-License-Identifier: Apache-2.0
"""Tests for Layer 2 binary .safetensors header introspection and Layer 4 ABBA tournament referee."""
from __future__ import annotations

import json
import random
import struct
import tempfile
import unittest
from pathlib import Path

from fabrictune.introspect import introspect_checkpoint, read_safetensors_header
from fabrictune.tournament import (
    canonical_cfg_key,
    compare_stability_runs,
    select_deterministic_winner,
)


def _write_synthetic_safetensors(path: Path, header: dict) -> None:
    """Write ONLY the 8-byte LE header length + JSON header (zero payload bytes needed!)."""
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)


class TestIntrospectAndTournament(unittest.TestCase):
    def test_introspect_synthetic_safetensors_zero_weight_reads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "architectures": ["SyntheticHybridMoEForCausalLM"],
                "num_hidden_layers": 2,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "num_routed_experts": 16,
                "num_experts_per_tok": 2,
                "layer_types": ["attention", "mamba"],
            }
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            # Shard 0: embeddings + layer 0 (attention + 16 experts)
            hdr0 = {
                "__metadata__": {"format": "pt"},
                "model.embed_tokens.weight": {"dtype": "BF16", "shape": [1000, 4096], "data_offsets": [0, 8192000]},
                "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [8192000, 41746432]},
                "model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "F8_E4M3", "shape": [16, 1024, 4096], "data_offsets": [41746432, 108855296]},
                "model.layers.0.mlp.shared_expert.down_proj.weight": {"dtype": "BF16", "shape": [4096, 1024], "data_offsets": [108855296, 117243904]},
            }
            # Shard 1: layer 1 (mamba) + huge extra lookup table (128 MiB)
            big_tbl_bytes = 128 * 1024 * 1024
            hdr1 = {
                "model.layers.1.mamba.in_proj.weight": {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 33554432]},
                "ple_lookup_table.weight": {"dtype": "U8", "shape": [big_tbl_bytes], "data_offsets": [33554432, 33554432 + big_tbl_bytes]},
            }
            _write_synthetic_safetensors(root / "model-00001-of-00002.safetensors", hdr0)
            _write_synthetic_safetensors(root / "model-00002-of-00002.safetensors", hdr1)

            # Sanity-check individual header reader
            h0 = read_safetensors_header(root / "model-00001-of-00002.safetensors")
            self.assertIn("model.embed_tokens.weight", h0)

            graph = introspect_checkpoint(root, repo_id="org/synthetic-moe")
            self.assertEqual(graph["repo_id"], "org/synthetic-moe")
            self.assertEqual(graph["num_layers"], 2)
            self.assertEqual(graph["shard_count"], 2)
            self.assertEqual(graph["tensor_count"], 6)
            self.assertEqual(graph["layers"][0]["routed_expert_bytes"], 67108864)
            self.assertEqual(graph["layers"][0]["kv_bytes_per_token"], 2 * 8 * 128 * 2)
            # Layer 1 is mamba -> 0 KV cache bytes per token
            self.assertEqual(graph["layers"][1]["kv_bytes_per_token"], 0)
            self.assertEqual(graph["kv_bytes_per_token"], 4096)
            # Active decode bytes on layer 0 uses topk/E = 2/16 of routed experts
            expected_l0_active = (33554432 + 8388608) + int(round(67108864 * (2 / 16)))
            self.assertEqual(graph["layers"][0]["active_decode_bytes"], expected_l0_active)
            # Extra table detected
            self.assertEqual(len(graph["extra_tables"]), 1)
            self.assertEqual(graph["extra_tables"][0]["name"], "ple_lookup_table")
            self.assertEqual(graph["extra_tables"][0]["bytes"], big_tbl_bytes)

    def test_introspect_rejects_malicious_layer_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(
                json.dumps({"num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32}),
                encoding="utf-8",
            )
            bad_hdr = {
                "model.layers.3000000.self_attn.q_proj.weight": {
                    "dtype": "BF16",
                    "shape": [4096, 4096],
                    "data_offsets": [0, 33554432],
                }
            }
            _write_synthetic_safetensors(root / "model-00001-of-00001.safetensors", bad_hdr)
            with self.assertRaises(ValueError):
                introspect_checkpoint(root, repo_id="org/malicious")

    def test_tournament_golden_vectors_match_native_referee(self) -> None:
        # Vector 1: relative 1.5% floor keeps default
        def_cfg = {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}
        cand_cfg = {"sg_per_tg": 4, "rps": 4, "k_unroll": 2, "stage_x": 1}
        res1 = select_deterministic_winner(
            [
                {"cfg": def_cfg, "round_us": [100.0] * 15},
                {"cfg": cand_cfg, "round_us": [99.2] * 15},
            ],
            default_cfg=def_cfg,
            epsilon_us=0.5,
            hysteresis_pct=1.5,
        )
        self.assertEqual(res1["cfg"], def_cfg)
        self.assertEqual(res1["stats"]["tie_break_reason"], "kept_default_within_hysteresis")

        # Vector 2: 1.5 * IQR floor keeps default
        cand_jitter = [93.0, 94.0, 94.5, 95.0, 95.5, 96.0, 96.5, 97.0, 97.5, 98.0, 98.5, 99.0, 99.2, 99.5, 99.8]
        res2 = select_deterministic_winner(
            [
                {"cfg": def_cfg, "round_us": [100.0] * 15},
                {"cfg": cand_cfg, "round_us": cand_jitter},
            ],
            default_cfg=def_cfg,
        )
        self.assertEqual(res2["cfg"], def_cfg)

        # Vector 3: 10/15 paired wins fails 11/15 gate
        res3 = select_deterministic_winner(
            [
                {"cfg": def_cfg, "round_us": [100.0] * 15},
                {"cfg": cand_cfg, "round_us": [92.0] * 10 + [101.0] * 5},
            ],
            default_cfg=def_cfg,
        )
        self.assertEqual(res3["cfg"], def_cfg)

        # Vector 4: epsilon_us = 0.5 floor keeps default on 10 us kernel
        res4 = select_deterministic_winner(
            [
                {"cfg": def_cfg, "round_us": [10.0] * 15},
                {"cfg": cand_cfg, "round_us": [9.7] * 15},
            ],
            default_cfg=def_cfg,
        )
        self.assertEqual(res4["cfg"], def_cfg)

        # Vector 5: genuine 14/15 speedup beats default
        def_times = [100.0 + (i % 3) * 0.1 for i in range(15)]
        fast_times = [89.0 + (i % 3) * 0.1 for i in range(15)]
        fast_times[0] = 102.0
        res5 = select_deterministic_winner(
            [
                {"cfg": def_cfg, "round_us": def_times},
                {"cfg": cand_cfg, "round_us": fast_times},
            ],
            default_cfg=def_cfg,
        )
        self.assertEqual(res5["cfg"], cand_cfg)
        self.assertEqual(res5["stats"]["paired_wins"], 14)
        self.assertEqual(res5["stats"]["tie_break_reason"], "clear_winner")

        # Vector 6: permutation-invariant canonical tie-break across 20 shuffles
        expected = {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}
        base_cands = [
            {"cfg": {"sg_per_tg": 4, "rps": 4, "k_unroll": 1, "stage_x": 0}, "round_us": [120.0] * 15},
            {"cfg": {"sg_per_tg": 8, "rps": 4, "k_unroll": 2, "stage_x": 1}, "round_us": [90.0] * 15},
            {"cfg": expected, "round_us": [90.4] * 15},
            {"cfg": {"sg_per_tg": 4, "rps": 2, "k_unroll": 1, "stage_x": 0}, "round_us": [90.2] * 15},
            {"cfg": {"sg_per_tg": 2, "rps": 4, "k_unroll": 2, "stage_x": 0}, "round_us": [90.1] * 15},
        ]
        rng = random.Random(20261202)
        for _ in range(20):
            perm = list(base_cands)
            rng.shuffle(perm)
            r = select_deterministic_winner(perm, default_cfg=base_cands[0]["cfg"])
            self.assertEqual(r["cfg"], expected)
            self.assertEqual(r["stats"]["tie_break_reason"], "canonical_tie_break")

        # Generic non-4-tuple config canonical key works too
        self.assertLess(canonical_cfg_key({"b": 1, "a": 1}), canonical_cfg_key({"b": 1, "a": 2}))

        # Split-K / warp (nw/mt/sk) config canonical key matches native order (stages, sk, nw, mt, chunk_r)
        self.assertEqual(
            canonical_cfg_key({"stages": 2, "sk": 4, "nw": 8, "mt": 16, "chunk_r": 64}),
            (2, 4, 8, 16, 64),
        )
        self.assertLess(
            canonical_cfg_key({"nw": 4, "mt": 16, "sk": 1}),
            canonical_cfg_key({"nw": 4, "mt": 16, "sk": 2}),
        )

        # Stability comparison
        d1 = {"entries": [{"shape_key": "s0", "op": "gemv", "batch": 1, "cfg": expected}]}
        d2 = {"entries": [{"shape_key": "s0", "op": "gemv", "batch": 1, "cfg": expected}]}
        self.assertTrue(compare_stability_runs([d1, d2])["stability_verified"])
        d3 = {"entries": [{"shape_key": "s0", "op": "gemv", "batch": 1, "cfg": cand_cfg}]}
        self.assertFalse(compare_stability_runs([d1, d3])["stability_verified"])


if __name__ == "__main__":
    unittest.main()
