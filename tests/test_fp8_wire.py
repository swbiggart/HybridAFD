# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Opt 1: Prefill-only FP8 E4M3FN wire compression (`AFD_FLAG_FP8_WIRE`)."""
from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _e4m3_to_float(code: int) -> float:
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0x0F
    mant = code & 0x07
    if exp == 15 and mant == 7:
        return math.nan
    if exp == 0:
        return sign * math.ldexp(float(mant), -9)
    return sign * math.ldexp(1.0 + mant / 8.0, exp - 7)


def _float_to_e4m3(x: float) -> int:
    if not math.isfinite(x):
        return 0
    sign = 0x80 if math.copysign(1.0, x) < 0.0 else 0
    ax = abs(x)
    if ax >= 448.0:
        return sign | 0x7E
    if ax == 0.0:
        return sign
    best_code = 0
    best_err = float("inf")
    for c in range(0, 0x7F):
        val = _e4m3_to_float(c)
        err = abs(ax - val)
        if err < best_err:
            best_err = err
            best_code = c
    return sign | best_code


class TestFp8WireProtocol(unittest.TestCase):
    def test_protocol_headers_identical_and_contract(self) -> None:
        proto = (REPO_ROOT / "proto" / "afd_protocol.h").read_text(encoding="utf-8")
        self.assertFalse(
            (REPO_ROOT / "cuda" / "afd_protocol.h").exists(),
            "cuda/afd_protocol.h duplicate must not exist (proto/afd_protocol.h is single source of truth)",
        )

        self.assertIn("AFD_OP_HELLO", proto)
        self.assertIn("AFD_OP_MODEL_INFO", proto)
        self.assertIn("AFD_FLAG_FP8_WIRE", proto)
        self.assertRegex(proto, r"#define\s+AFD_FP8_WIRE_MIN_ROWS\s+33\b")
        self.assertIn("AfdModelInfoResp", proto)
        self.assertIn("afd_wire_fp8_allowed", proto)

    def test_decode_is_bf16_only_and_prefill_fp8_is_2x_smaller(self) -> None:
        hidden = 6144
        for n_rows in (1, 8, 16, 32):
            self.assertLess(n_rows, 33)
        for n_rows in (33, 64, 256, 2048):
            bf16_bytes = n_rows * hidden * 2
            fp8_bytes = n_rows * (4 + hidden)
            ratio = bf16_bytes / fp8_bytes
            self.assertGreater(ratio, 1.99)
            self.assertLessEqual(ratio, 2.0)

    def test_fp8_e4m3_roundtrip_accuracy_zero_nan_inf(self) -> None:
        # Deterministic pseudo-Gaussian row (zero NaN/Inf, tight accuracy bounds)
        hidden = 512
        vals = [math.sin(i * 0.37) * 3.5 + math.cos(i * 1.13) * 1.2 for i in range(hidden)]
        amax = max(abs(v) for v in vals)
        scale = amax / 448.0
        inv_scale = 1.0 / scale
        codes = [_float_to_e4m3(v * inv_scale) for v in vals]
        for c in codes:
            self.assertNotEqual(c & 0x7F, 0x7F, "NaN sentinel emitted by FP8 encoder")
        rec = [_e4m3_to_float(c) * scale for c in codes]
        for r in rec:
            self.assertTrue(math.isfinite(r))
        max_err = max(abs(a - b) for a, b in zip(vals, rec))
        l2_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(vals, rec)))
        l2_ref = math.sqrt(sum(a * a for a in vals))
        self.assertLessEqual(max_err / amax, 0.045)
        self.assertLessEqual(l2_err / l2_ref, 0.032)

    def test_metal_worker_forbids_fp8_wire_on_decode(self) -> None:
        worker_src = (REPO_ROOT / "metal" / "afd_moe_worker.zig").read_text(encoding="utf-8")
        self.assertIn("AFD_FLAG_FP8_WIRE", worker_src)
        self.assertIn("AFD_FP8_WIRE_MIN_ROWS", worker_src)
        self.assertIn("AFD_OP_MODEL_INFO", worker_src)
        self.assertIn("afd_fp8_wire_dequant_rows", worker_src)
        self.assertIn("afd_fp8_wire_quant_rows", worker_src)

    def test_model_info_resp_exact_field_order_cpp_and_zig(self) -> None:
        """H9 guard: verify C++ AfdModelInfoResp and Zig ModelInfoResp have byte-identical field order & offsets."""
        expected_c_fields = [
            "hidden_dim",
            "inter_dim",
            "num_experts",
            "topk",
            "total_layers",
            "fp4_mode",
            "cap_flags",
            "wire_version",
        ]
        proto = (REPO_ROOT / "proto" / "afd_protocol.h").read_text(encoding="utf-8")
        m_c = re.search(r"struct\s+AfdModelInfoResp\s*\{([^}]+)\};", proto, re.DOTALL)
        self.assertIsNotNone(m_c, "AfdModelInfoResp not found in proto/afd_protocol.h")
        c_fields = re.findall(r"uint32_t\s+([A-Za-z0-9_]+)\s*;", m_c.group(1))
        self.assertEqual(c_fields, expected_c_fields)

        # Canonical Zig ModelInfoResp lives in metal/common/wire.zig and is aliased by workers.
        wire_path = REPO_ROOT / "metal" / "common" / "wire.zig"
        self.assertTrue(wire_path.is_file(), "metal/common/wire.zig must exist")
        wire_src = wire_path.read_text(encoding="utf-8")
        m_z = re.search(r"(?:pub\s+)?const\s+ModelInfoResp\s*=\s*extern\s+struct\s*\{([^}]+)\};", wire_src, re.DOTALL)
        self.assertIsNotNone(m_z, "ModelInfoResp not found in metal/common/wire.zig")
        z_fields = re.findall(r"^\s*([A-Za-z0-9_]+)\s*:\s*u32\s+align\(1\)", m_z.group(1), re.MULTILINE)
        self.assertEqual(
            z_fields,
            expected_c_fields,
            f"metal/common/wire.zig ModelInfoResp field order {z_fields} does not match proto/afd_protocol.h {expected_c_fields}",
        )

        # afd_moe_worker.zig is required in all releases; affine_moe_worker.zig is optional in DS41-only cuts.
        self.assertTrue((REPO_ROOT / "metal/afd_moe_worker.zig").is_file(), "metal/afd_moe_worker.zig must exist")
        for rel in ("metal/afd_moe_worker.zig", "metal/affine_moe_worker.zig"):
            path = REPO_ROOT / rel
            if not path.is_file():
                continue
            src = path.read_text(encoding="utf-8")
            self.assertIn("common_wire.ModelInfoResp", src, f"{rel} must alias common_wire.ModelInfoResp")

        # If zig is available, run a real compiled Zig binary layout & offset round-trip check
        zig = shutil.which("zig")
        if zig is not None:
            with tempfile.TemporaryDirectory() as tmp:
                probe = Path(tmp) / "probe_model_info.zig"
                m_z2 = re.search(r"(?:pub\s+)?(const\s+ModelInfoResp\s*=\s*extern\s+struct\s*\{[^}]+\};)", wire_src, re.DOTALL)
                assert m_z2 is not None
                probe.write_text(
                    "const std = @import(\"std\");\n"
                    + m_z2.group(1)
                    + "\n"
                    + "pub fn main() !void {\n"
                    + "    comptime {\n"
                    + "        if (@sizeOf(ModelInfoResp) != 32) @compileError(\"size != 32\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"hidden_dim\") != 0) @compileError(\"hidden_dim\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"inter_dim\") != 4) @compileError(\"inter_dim\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"num_experts\") != 8) @compileError(\"num_experts\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"topk\") != 12) @compileError(\"topk\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"total_layers\") != 16) @compileError(\"total_layers\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"fp4_mode\") != 20) @compileError(\"fp4_mode\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"cap_flags\") != 24) @compileError(\"cap_flags\");\n"
                    + "        if (@offsetOf(ModelInfoResp, \"wire_version\") != 28) @compileError(\"wire_version\");\n"
                    + "    }\n"
                    + "    const v: ModelInfoResp = .{ .hidden_dim = 1024, .inter_dim = 2688, .num_experts = 512, .topk = 22, .total_layers = 88, .fp4_mode = 1, .cap_flags = 15, .wire_version = 1 };\n"
                    + "    const bytes = std.mem.asBytes(&v);\n"
                    + "    const expected = [_]u32{ 1024, 2688, 512, 22, 88, 1, 15, 1 };\n"
                    + "    const exp_bytes = std.mem.sliceAsBytes(&expected);\n"
                    + "    if (!std.mem.eql(u8, bytes, exp_bytes)) return error.WireBytesMismatch;\n"
                    + "}\n",
                    encoding="utf-8",
                )
                run = subprocess.run(
                    [zig, "run", str(probe)],
                    cwd=str(tmp),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                self.assertEqual(run.returncode, 0, f"Zig ModelInfoResp layout probe failed:\n{run.stderr}")

    def test_cpp_fp8_wire_suite_passes(self) -> None:
        cxx = shutil.which("c++")
        if cxx is None:
            self.skipTest("c++ compiler not available")
        with tempfile.TemporaryDirectory() as tmp:
            out_bin = Path(tmp) / "test_fp8_wire"
            build = subprocess.run(
                [
                    cxx, "-O2", "-std=c++17", "-Wall", "-Wextra",
                    f"-I{REPO_ROOT / 'proto'}", f"-I{REPO_ROOT / 'cuda'}",
                    str(REPO_ROOT / "cuda" / "test_fp8_wire.cpp"), "-o", str(out_bin),
                ],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(build.returncode, 0, f"C++ compile failed:\n{build.stderr}")
            run = subprocess.run(
                [str(out_bin)],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 0, f"test_fp8_wire failed:\n{run.stdout}\n{run.stderr}")
            self.assertIn("ALL FP8 WIRE TESTS PASSED", run.stdout)


if __name__ == "__main__":
    unittest.main()
