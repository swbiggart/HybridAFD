"""Unit tests for Qwen4-35B-A3B (FP8 & BF16) catalog, CLI, slicer, and tuning tables."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli.catalog import Catalog  # noqa: E402
from cli.errors import HybridAFDError  # noqa: E402
from cli.main import build_parser  # noqa: E402
from cli.plan_cmd import PROVEN_PRESETS, run_plan_cmd  # noqa: E402
from cli.serve_cmd import AFD_WIRE_MAGIC_EP_EXT, _wire_magic_for_model, run_serve_cmd  # noqa: E402
from cli.worker_cmd import build_worker_argv, run_worker_cmd  # noqa: E402


class TestQwen4Support(unittest.TestCase):
    def _mock_catalog_with_shas(self) -> Catalog:
        raw = json.loads((REPO_ROOT / "models" / "catalog.json").read_text(encoding="utf-8"))
        for m in raw["models"]:
            if m["slug"] in ("qwen4-35b-fp8", "qwen4-35b-bf16"):
                if not m.get("golden_shas"):
                    m["golden_shas"] = {"smoke": "0123456789abcdef"}
                if not m.get("measured_receipts"):
                    m["measured_receipts"] = ["benchmarks/archive/receipts/sim5090_b1_qwen35_122b_q8.json"]
        return Catalog(raw)

    def test_catalog_entries_and_wire_magic(self) -> None:
        cat = self._mock_catalog_with_shas()
        fp8 = cat.get_model("qwen4-35b-fp8")
        bf16 = cat.get_model("qwen4-35b-bf16")
        self.assertEqual(fp8["quant_family"], "fp8")
        self.assertEqual(bf16["quant_family"], "bf16")
        self.assertEqual(fp8["layers"], 40)
        self.assertEqual(bf16["layers"], 40)
        self.assertEqual(set(fp8["cuda_targets"]), {"sm_120", "sm_121"})
        self.assertEqual(set(bf16["cuda_targets"]), {"sm_120", "sm_121"})
        self.assertEqual(_wire_magic_for_model(fp8), AFD_WIRE_MAGIC_EP_EXT)
        self.assertEqual(_wire_magic_for_model(bf16), AFD_WIRE_MAGIC_EP_EXT)

    def test_worker_argv_uses_fp8_and_bf16_modes(self) -> None:
        cat = self._mock_catalog_with_shas()
        for slug, mode in (("qwen4-35b-fp8", "fp8"), ("qwen4-35b-bf16", "bf16")):
            model = cat.get_model(slug)
            argv = build_worker_argv(
                model,
                binary=Path("/tmp/hybridafd-mac-worker"),
                weights_dir=Path("/tmp/qwen4"),
                local_layers=12,
                bind_ip="127.0.0.1",
                port=29950,
                allow_peer=None,
                unsafe_no_auth=False,
                tuning_path=None,
            )
            self.assertIn("--fp4-mode", argv)
            self.assertEqual(argv[argv.index("--fp4-mode") + 1], mode)
            self.assertEqual(argv[argv.index("--start-layer") + 1], "12")

    def test_single_gpu_and_ple_offload_flags(self) -> None:
        cat = self._mock_catalog_with_shas()
        parser = build_parser()
        args = parser.parse_args([
            "serve",
            "--model", "qwen4-35b-fp8",
            "--weights", "/tmp/nonexistent-qwen4",
            "--worker", "127.0.0.1:29950",
            "--local-layers", "20",
            "--ple-offload", "nvme",
            "--skip-worker-probe",
            "--dry-run",
        ])
        res = run_serve_cmd(args, catalog=cat, gpu_probe_fn=lambda: {"driver_ok": False})
        self.assertTrue(res["ok"])
        self.assertEqual(res["env"]["AFD_PLE_OFFLOAD"], "nvme")
        self.assertEqual(res["env"]["AFD_LOCAL_LAYERS"], "20")
        self.assertEqual(res["env"]["AFD_WORKER"], "127.0.0.1:29950")

        # Reject --gpus 2 for qwen4-35b-fp8 on both serve and worker
        args_tp2 = parser.parse_args([
            "serve",
            "--model", "qwen4-35b-fp8",
            "--weights", "/tmp/nonexistent-qwen4",
            "--worker", "127.0.0.1:29950",
            "--gpus", "2",
            "--skip-worker-probe",
            "--dry-run",
        ])
        with self.assertRaises(HybridAFDError) as ctx:
            run_serve_cmd(args_tp2, catalog=cat, gpu_probe_fn=lambda: {"driver_ok": False})
        self.assertEqual(ctx.exception.code, "ERR_INVALID_ARGS")

        wargs_tp2 = parser.parse_args([
            "worker",
            "--model", "qwen4-35b-bf16",
            "--weights", "/tmp/nonexistent-qwen4",
            "--gpus", "2",
            "--dry-run",
        ])
        with self.assertRaises(HybridAFDError) as wctx:
            run_worker_cmd(wargs_tp2, catalog=cat, mac_probe_fn=lambda: {"os": "Darwin", "ram_gib": 128.0, "wired_limit_mb": 0, "swap_used_mb": 0.0, "chip_slug": "apple_m5_max"})
        self.assertEqual(wctx.exception.code, "ERR_INVALID_ARGS")

    def test_plan_for_sm120_and_sm121(self) -> None:
        cat = self._mock_catalog_with_shas()
        parser = build_parser()
        for slug, vram, mac_ram, arch, extra in (
            ("qwen4-35b-fp8", "16", "48", "sm_120", ["--context", "36864", "--slots", "4"]),
            ("qwen4-35b-fp8", "32", "48", "sm_120", []),
            ("qwen4-35b-bf16", "32", "128", "sm_120", []),
            ("qwen4-35b-bf16", "96", "128", "sm_120", []),
            ("qwen4-35b-bf16", "128", "128", "sm_121", []),
        ):
            args = parser.parse_args([
                "plan",
                "--model", slug,
                "--vram", vram,
                "--mac-ram", mac_ram,
                "--gpu-arch", arch,
                *extra,
            ])
            res = run_plan_cmd(args, catalog=cat)
            self.assertTrue(res["ok"], f"plan failed for {slug} {arch} {vram}G+{mac_ram}G")
            self.assertEqual(res["selected"]["model"], slug)

    def test_qwen4_presets_resolve_to_committed_receipts(self) -> None:
        cat = Catalog.load()
        parser = build_parser()
        for preset_name in (
            "1x-rtx5090-48g-qwen4-fp8",
            "1x-rtx6000-512g-qwen4-bf16-2x1m",
        ):
            args = parser.parse_args(["plan", "--preset", preset_name])
            res = run_plan_cmd(args, catalog=cat)
            self.assertTrue(res["ok"], f"preset {preset_name} failed")
            self.assertEqual(res["preset"], preset_name)
            preset = PROVEN_PRESETS[preset_name]
            self.assertEqual(res["selected"]["split"]["local_layers"], preset.local_layers)
            receipt_rel = res["selected"]["performance"]["receipt"]
            self.assertEqual(receipt_rel, preset.receipt)
            self.assertTrue((REPO_ROOT / receipt_rel).is_file(), f"Missing receipt {receipt_rel}")

    def test_qwen4_tuning_tables_present_and_valid(self) -> None:
        for fname in (
            "defaults_fp8.json",
            "defaults_bf16.json",
            "apple_m4_pro_fp8.json",
            "apple_m4_pro_bf16.json",
            "apple_m5_max_fp8.json",
            "apple_m5_max_bf16.json",
            "apple_m5_ultra_fp8.json",
            "apple_m5_ultra_bf16.json",
        ):
            p = REPO_ROOT / "tuning" / fname
            self.assertTrue(p.is_file(), f"Missing tuning table: {fname}")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIn("entries", data)
            self.assertGreater(len(data["entries"]), 0)

    def test_qwen4_hf_loader_zig_unit_tests(self) -> None:
        import shutil
        import subprocess
        zig_bin = shutil.which("zig")
        loader = REPO_ROOT / "metal" / "qwen4_hf_loader.zig"
        self.assertTrue(loader.is_file(), "Missing metal/qwen4_hf_loader.zig")
        if zig_bin:
            proc = subprocess.run(
                [zig_bin, "test", "-lc", str(loader)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, f"zig test failed:\n{proc.stderr}\n{proc.stdout}")

    def test_qwen4_prefill_gemm_metal_row_invariance(self) -> None:
        import platform
        import shutil
        import subprocess

        src = REPO_ROOT / "tests" / "test_qwen4_prefill_gemm_invariance.mm"
        self.assertTrue(src.is_file(), "Missing tests/test_qwen4_prefill_gemm_invariance.mm")
        if platform.system() != "Darwin" or not shutil.which("clang++"):
            self.skipTest("Metal prefill invariance test requires macOS + clang++")
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "test_qwen4_prefill_gemm_invariance"
            comp = subprocess.run(
                [
                    "/usr/bin/clang++",
                    "-O2",
                    "-std=c++17",
                    "-fobjc-arc",
                    "-framework",
                    "Metal",
                    "-framework",
                    "Foundation",
                    str(src),
                    "-o",
                    str(bin_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(comp.returncode, 0, f"clang++ failed:\n{comp.stderr}")
            run = subprocess.run(
                [str(bin_path), str(REPO_ROOT)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(run.returncode, 0, f"Metal invariance test failed:\n{run.stderr}\n{run.stdout}")
            if "SKIP: no Metal device" not in run.stderr:
                self.assertIn("[PASS=true] qwen4_bf16_mma_prefill", run.stdout)
                self.assertIn("[PASS=true] qwen4_fp8_mma_prefill", run.stdout)
                if "qwen4_bf16_nax_prefill(BM64)" in run.stdout:
                    self.assertIn("[PASS=true] qsa_flash_nax_paged 0-ULP", run.stdout)
                    self.assertIn("[PASS=true] idx_scores_nax_paged 0-ULP", run.stdout)

    def test_qwen4_standalone_baseline_receipt(self) -> None:
        baseline = REPO_ROOT / "benchmarks" / "baselines" / "standalone_m5ultra_512g_qwen4_bf16.json"
        self.assertTrue(baseline.is_file(), "Missing standalone M5 Ultra Qwen4 baseline JSON")
        data = json.loads(baseline.read_text(encoding="utf-8"))
        mtp_exact = str(data["metrics"]["parity"]["mtp_on_vs_off_exact"])
        m_num, m_den = (int(x) for x in mtp_exact.split("/"))
        self.assertGreaterEqual(m_den, 7)
        self.assertEqual(m_num, m_den, f"Expected 100% exact MTP parity, got {mtp_exact}")
        self.assertTrue(data["metrics"]["parity"]["cold_warm_8k_exact"])
        self.assertTrue(data["metrics"]["parity"]["cold_warm_32k_exact"])
        mem = data["metrics"]["memory"]
        self.assertEqual(mem.get("mac_swap_used_mb", mem.get("swap_mb")), 0.0)


if __name__ == "__main__":
    unittest.main()
