# SPDX-License-Identifier: Apache-2.0
"""Tests for all 6 fabrictune schemas, bundled Silicon Receipts, hw_probe, and TCP fallback."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from fabrictune import (
    ALL_SCHEMAS,
    HARDWARE_RECEIPT_SCHEMA,
    LINK_BASELINE_SCHEMA,
    PLACEMENT_PLAN_SCHEMA,
    PREDICTED_BENCHMARK_SCHEMA,
    TUNING_TABLE_SCHEMA,
)
from fabrictune.hw_probe import (
    _find_or_build_prober,
    build_cuda_probe_cmd,
    canonical_sku_id,
    detect_apple_gpu_cores,
    list_hardware_receipt_ids,
    load_all_hardware_receipts,
    load_hardware_receipt,
    load_link_baselines,
    probe_cuda_silicon,
    probe_tcp_python_fallback,
    read_prober_source,
    verify_prober_path_safety,
)
from fabrictune.schemas import (
    validate_hardware_receipt,
    validate_link_baseline,
    validate_placement_plan,
    validate_predicted_benchmark,
    validate_tuning_table,
)


class _FakeProc:
    def __init__(self, rc: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = rc
        self.stdout = stdout
        self.stderr = stderr


class TestSchemasAndReceipts(unittest.TestCase):
    EXPECTED_LAB_SKUS = [
        "apple_m4_pro_20c",
        "apple_m5_max_40c",
        "apple_m5_ultra_80c",
        "nvidia_dgx_spark_gb10",
        "nvidia_rtx_pro_6000_maxq",
    ]
    EXPECTED_CLOUD_SKUS = [
        "nvidia_a100_sxm4",
        "nvidia_h100_pcie",
        "nvidia_h200_sxm",
        "nvidia_l40s",
        "nvidia_rtx_3090",
        "nvidia_rtx_4080_super",
        "nvidia_rtx_4090",
        "nvidia_rtx_5080",
        "nvidia_rtx_5090",
        "nvidia_rtx_6000_ada",
        "nvidia_rtx_a6000",
        "nvidia_rtx_pro_6000",
    ]
    EXPECTED_ALL_SKUS = sorted(EXPECTED_LAB_SKUS + EXPECTED_CLOUD_SKUS)

    def test_all_six_schemas_registered(self) -> None:
        self.assertEqual(len(ALL_SCHEMAS), 6)
        for val in ALL_SCHEMAS.values():
            self.assertRegex(val, r"^fabrictune\.[a-z0-9_]+\.v1$")

    def test_all_bundled_silicon_receipts_valid_and_within_contract(self) -> None:
        ids = list_hardware_receipt_ids()
        # Pre-v0.3.0 public exports ship only the 5 lab-native receipts; lab & v0.3.0+ ship all 17.
        expected_skus = self.EXPECTED_LAB_SKUS if len(ids) == len(self.EXPECTED_LAB_SKUS) else self.EXPECTED_ALL_SKUS
        self.assertEqual(ids, expected_skus)
        receipts = load_all_hardware_receipts()
        self.assertEqual(sorted(receipts.keys()), expected_skus)
        lab_set = set(self.EXPECTED_LAB_SKUS)
        for sku_id, rec in receipts.items():
            self.assertEqual(validate_hardware_receipt(rec), [], f"{sku_id} failed validation")
            self.assertEqual(rec["schema"], HARDWARE_RECEIPT_SCHEMA)
            if sku_id in lab_set:
                self.assertEqual(rec["provenance"]["source"], "lab_native")
            else:
                self.assertTrue(
                    str(rec["provenance"]["source"]).startswith("cloud_burst:vastai:"),
                    f"{sku_id} unexpected provenance source: {rec['provenance']['source']!r}",
                )
            self.assertGreaterEqual(rec["ceilings"]["dram_probe_window_ms"], 5.0)
            self.assertTrue(rec["verification"]["parity_0ulp_ok"])
            ggo = rec["ceilings"].get("grouped_gemm_occupancy") or {}
            if ggo.get("large_pool_opt_in") is True:
                self.assertGreater(rec["verification"]["probe_footprint_mib"], 512.0)
                self.assertLessEqual(rec["verification"]["probe_footprint_mib"], 2048.0)
            else:
                self.assertLessEqual(rec["verification"]["probe_footprint_mib"], 512.0)
            self.assertGreaterEqual(rec["verification"]["warmup_ms"], 650)
            self.assertLess(rec["verification"]["cv_pct"], 1.5)
            if rec["vendor"] == "apple":
                self.assertIsNone(rec["ceilings"]["fp8_tflops"])
                self.assertIsNone(rec["ceilings"]["fp4_tflops"])
            elif rec["arch"] in ("sm_120", "sm_121"):
                self.assertGreater(rec["ceilings"]["fp4_tflops"], rec["ceilings"]["fp8_tflops"])
                self.assertGreater(rec["ceilings"]["fp8_tflops"], rec["ceilings"]["fp16_tflops"])
            elif rec["arch"] in ("sm_89", "sm_90", "sm_90a"):
                self.assertIsNone(rec["ceilings"]["fp4_tflops"])
                self.assertGreater(rec["ceilings"]["fp8_tflops"], rec["ceilings"]["fp16_tflops"])
                if rec["arch"] in ("sm_90", "sm_90a"):
                    tbp = rec["ceilings"]["tflops_by_path"]
                    self.assertIsNone(tbp["ptx_tc"]["fp8"])
                    self.assertAlmostEqual(rec["ceilings"]["fp8_tflops"], tbp["cublaslt_dense"]["fp8"], places=3)
            elif rec["arch"] in ("sm_80", "sm_86"):
                self.assertIsNone(rec["ceilings"]["fp8_tflops"])
                self.assertIsNone(rec["ceilings"]["fp4_tflops"])

    def test_hardware_receipt_fail_closed_validation(self) -> None:
        rec = load_hardware_receipt("apple_m5_ultra_80c")
        self.assertIsNotNone(rec)
        assert rec is not None

        bad_schema = copy.deepcopy(rec)
        bad_schema["schema"] = "fabrictune.hardware_receipt.v99"
        self.assertTrue(validate_hardware_receipt(bad_schema))

        bad_cv = copy.deepcopy(rec)
        bad_cv["verification"]["cv_pct"] = 2.1
        self.assertTrue(validate_hardware_receipt(bad_cv))

        bad_win = copy.deepcopy(rec)
        bad_win["ceilings"]["dram_probe_window_ms"] = 2.5
        self.assertTrue(validate_hardware_receipt(bad_win))

        bad_parity = copy.deepcopy(rec)
        bad_parity["verification"]["parity_0ulp_ok"] = False
        self.assertTrue(validate_hardware_receipt(bad_parity))

        bad_fp = copy.deepcopy(rec)
        bad_fp["verification"]["probe_footprint_mib"] = 600.0
        self.assertTrue(validate_hardware_receipt(bad_fp))

        # Unknown extra keys inside ceilings must be rejected (prevents host-specific leakage)
        bad_extra_ceil = copy.deepcopy(rec)
        bad_extra_ceil["ceilings"]["vram_gib"] = 96.0
        self.assertTrue(validate_hardware_receipt(bad_extra_ceil))

    def test_link_baselines_valid_and_physical_classes_only(self) -> None:
        doc = load_link_baselines()
        self.assertEqual(doc["schema"], LINK_BASELINE_SCHEMA)
        self.assertEqual(validate_link_baseline(doc), [])
        self.assertEqual(
            sorted(doc["classes"].keys()),
            ["100gbe", "10gbe", "1gbe", "2.5gbe", "25gbe", "40g_usb4", "80g_tb5", "tb5_pcie_100gbe"],
        )
        self.assertEqual(doc["classes"]["25gbe"]["jumbo_mtu"], 9000)
        self.assertEqual(doc["classes"]["100gbe"]["jumbo_mtu"], 9000)
        self.assertEqual(doc["classes"]["tb5_pcie_100gbe"]["jumbo_mtu"], 2034)
        self.assertEqual(doc["classes"]["tb5_pcie_100gbe"]["expected_rtt_p50_us"], 85.0)
        self.assertEqual(doc["classes"]["tb5_pcie_100gbe"]["expected_bw_bidir_GB_s"], 2.8)

    def test_prober_sources_bundled_as_package_data(self) -> None:
        for fname in ("metal_probe.mm", "cuda_probe.cu", "tcp_probe.c"):
            src = read_prober_source(fname)
            self.assertGreater(len(src), 500)

    def test_tuning_table_and_placement_fail_closed(self) -> None:
        tbl = {
            "schema": TUNING_TABLE_SCHEMA,
            "sku_id": "apple_m5_ultra_80c",
            "backend": "metal",
            "entries": [
                {
                    "op": "gemv",
                    "shape_key": "geo_h4096_i1024",
                    "batch": 1,
                    "n_uniq": 8,
                    "pairs": 8,
                    "cfg": {"tile_m": 4, "unroll": 2},
                    "median_us": 32.5,
                    "parity_ok": True,
                }
            ],
        }
        self.assertEqual(validate_tuning_table(tbl), [])
        bad_tbl = copy.deepcopy(tbl)
        bad_tbl["schema"] = "wrong"
        self.assertTrue(validate_tuning_table(bad_tbl))

        bad_plan = {"schema": PLACEMENT_PLAN_SCHEMA, "adapter": "x"}
        self.assertTrue(validate_placement_plan(bad_plan))

        bad_pred = {"schema": PREDICTED_BENCHMARK_SCHEMA, "source": "measured"}
        self.assertTrue(validate_predicted_benchmark(bad_pred))

    def test_canonical_sku_id_and_apple_gpu_core_detector(self) -> None:
        self.assertEqual(canonical_sku_id("apple", "Apple M5 Ultra", 80), "apple_m5_ultra_80c")
        self.assertEqual(canonical_sku_id("apple", "Apple M4 Max", 32), "apple_m4_max_32c")
        self.assertEqual(canonical_sku_id("apple", "Apple M4 Max", 40), "apple_m4_max_40c")
        self.assertEqual(
            canonical_sku_id("nvidia", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 188),
            "nvidia_rtx_pro_6000_maxq",
        )
        self.assertEqual(
            canonical_sku_id("nvidia", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 188),
            "nvidia_rtx_pro_6000",
        )
        self.assertEqual(
            canonical_sku_id("nvidia", "NVIDIA RTX PRO 6000 Blackwell Server Edition", 188),
            "nvidia_rtx_pro_6000_server",
        )
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA GH200 480GB", 132), "nvidia_gh200")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA A100-SXM4-80GB", 108), "nvidia_a100_80gb_sxm4")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA GeForce RTX 5090", 170), "nvidia_rtx_5090")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA GeForce RTX 5080", 84), "nvidia_rtx_5080")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA GeForce RTX 4090", 128), "nvidia_rtx_4090")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA GeForce RTX 4080 SUPER", 80), "nvidia_rtx_4080_super")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA GeForce RTX 3090", 82), "nvidia_rtx_3090")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA RTX 6000 Ada Generation", 142), "nvidia_rtx_6000_ada")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA RTX A6000", 84), "nvidia_rtx_a6000")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA L40S", 142), "nvidia_l40s")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA A100-SXM4-40GB", 108), "nvidia_a100_sxm4")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA H100 PCIe", 114), "nvidia_h100_pcie")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA H100 80GB HBM3", 132), "nvidia_h100_sxm")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA H200", 132), "nvidia_h200_sxm")
        self.assertEqual(canonical_sku_id("nvidia", "NVIDIA GB10", 48), "nvidia_dgx_spark_gb10")

        # Large >128 KiB ioreg output
        big_ioreg = (" " * 140000) + '\n"model" = "Apple M4 Max"\n"gpu-core-count" = 40\n'
        name, cores = detect_apple_gpu_cores(run_fn=lambda cmd, **_kw: _FakeProc(0, big_ioreg))
        self.assertEqual(name, "Apple M4 Max")
        self.assertEqual(cores, 40)

        # Fallback to system_profiler when ioreg fails
        def _fallback_run(cmd, **_kw):
            if cmd[0] == "ioreg":
                return _FakeProc(1, "")
            return _FakeProc(
                0,
                '{"SPDisplaysDataType": [{"sppci_model": "Apple M5 Max", "sppci_cores": "40"}]}',
            )

        name2, cores2 = detect_apple_gpu_cores(run_fn=_fallback_run)
        self.assertEqual(name2, "Apple M5 Max")
        self.assertEqual(cores2, 40)

    def test_tcp_python_fallback_loopback(self) -> None:
        hdr_fmt = "!IIII"
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _recv_exact(conn: socket.socket, n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                chunk = conn.recv(n - len(buf))
                if not chunk:
                    raise EOFError
                buf.extend(chunk)
            return bytes(buf)

        def _serve() -> None:
            conn, _ = srv.accept()
            payload_buf = b"\xa5" * (1024 * 1024)
            try:
                while True:
                    hdr = _recv_exact(conn, 16)
                    kind, tx_b, rx_b, seq = struct.unpack(hdr_fmt, hdr)
                    if kind == 9:
                        break
                    if tx_b:
                        _ = _recv_exact(conn, tx_b)
                    conn.sendall(struct.pack(hdr_fmt, kind, 0, rx_b, seq))
                    if rx_b:
                        conn.sendall(payload_buf[:rx_b])
            except EOFError:
                pass
            finally:
                conn.close()
                srv.close()

        th = threading.Thread(target=_serve, daemon=True)
        th.start()
        res = probe_tcp_python_fallback("127.0.0.1", port, rtt_iters=6, bulk_rounds=2)
        th.join(timeout=5.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["probe_backend"], "python_fallback")
        self.assertGreater(res["rtt_p50_us"], 0.0)
        self.assertGreater(res["bw_bidir_GB_s"], 0.0)
        self.assertIn("4096", res["rtt_by_size"])
        self.assertIn("10240", res["rtt_by_size"])
        self.assertIn("65536", res["rtt_by_size"])

    def test_tcp_clamped_buffer_bidir_4x4mib_no_deadlock(self) -> None:
        """Regression test for P1-2: clamp SO_SNDBUF/SO_RCVBUF to Linux default 212992 B
        and verify 4 x 4 MiB BIDIR completes cleanly without deadlock in both native C
        and pure-Python fallback!
        """
        clamped_buf = 212992  # Linux stock net.core.rmem_max / wmem_max (425984 doubled)
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache"
            cdir.mkdir(mode=0o700)
            os.chmod(cdir, 0o700)

            if cc:
                bin_path = _find_or_build_prober(
                    "fabrictune-tcp-probe",
                    "tcp_probe.c",
                    lambda src, out: [cc, "-O2", "-std=c11", str(src), "-lm", "-o", str(out)],
                    cache_dir=cdir,
                )
                self.assertIsNotNone(bin_path)
                assert bin_path is not None

                # 1. Native C server + Native C client clamped to 212992 B (4 x 4 MiB BIDIR)
                srv_proc = subprocess.Popen(
                    [
                        str(bin_path),
                        "--mode",
                        "server",
                        "--bind",
                        "127.0.0.1",
                        "--port",
                        "0",
                        "--max-clients",
                        "2",
                        "--sock-buf",
                        str(clamped_buf),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    assert srv_proc.stdout is not None
                    ready_line = srv_proc.stdout.readline().strip()
                    self.assertTrue(ready_line.startswith("READY "), f"Unexpected server output: {ready_line!r}")
                    port = int(ready_line.split()[1])

                    cli_proc = subprocess.run(
                        [
                            str(bin_path),
                            "--mode",
                            "client",
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(port),
                            "--rtt-iters",
                            "6",
                            "--bulk-rounds",
                            "2",
                            "--sock-buf",
                            str(clamped_buf),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=15.0,
                        check=False,
                    )
                    self.assertEqual(cli_proc.returncode, 0, f"Native clamped BIDIR failed: {cli_proc.stderr}")
                    native_res = json.loads(cli_proc.stdout)
                    self.assertTrue(native_res["ok"])
                    self.assertGreater(native_res["bw_bidir_GB_s"], 0.0)

                    # 2. Python fallback client (4 x 4 MiB, clamped 212992 B) vs clamped native C server
                    py_res = probe_tcp_python_fallback(
                        "127.0.0.1",
                        port,
                        rtt_iters=5,
                        bulk_rounds=2,
                        frame_bytes=4 * 1024 * 1024,
                        sock_buf_bytes=clamped_buf,
                        timeout_s=15.0,
                    )
                    self.assertTrue(py_res["ok"])
                    self.assertEqual(py_res["probe_backend"], "python_fallback")
                    self.assertGreater(py_res["bw_bidir_GB_s"], 0.0)
                finally:
                    srv_proc.wait(timeout=10.0)
                    if srv_proc.stdout is not None:
                        srv_proc.stdout.close()
                    if srv_proc.stderr is not None:
                        srv_proc.stderr.close()

    def test_prober_cache_sha256_invalidation_and_safety_checks(self) -> None:
        """Regression test for P1-6: per-user 0700 SHA-256-keyed cache, source-edit
        invalidation, wrong-permission rejection, and prebuilt SHA-256 verification.
        """
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "probers"
            cdir.mkdir(mode=0o700)
            os.chmod(cdir, 0o700)

            compile_calls: list[Path] = []

            def _fake_compile(src: Path, out: Path) -> list[str]:
                compile_calls.append(src)
                # Use /bin/sh to emit a tiny executable script into `out`
                return ["/bin/sh", "-c", f"printf '#!/bin/sh\\necho ok\\n' > '{out}' && chmod 700 '{out}'"]

            # Initial build populates <name>_<sha16>
            b1 = _find_or_build_prober(
                "fabrictune-test-probe",
                "tcp_probe.c",
                _fake_compile,
                cache_dir=cdir,
                source_override="// version 1\n",
            )
            self.assertIsNotNone(b1)
            assert b1 is not None
            sha1 = hashlib.sha256(b"// version 1\n").hexdigest()[:16]
            self.assertEqual(b1.name, f"fabrictune-test-probe_{sha1}")
            self.assertEqual(len(compile_calls), 1)
            self.assertEqual(stat.S_IMODE(os.stat(b1).st_mode) & 0o022, 0)

            # Second call with same source hits cache (no recompile)
            b1_cached = _find_or_build_prober(
                "fabrictune-test-probe",
                "tcp_probe.c",
                _fake_compile,
                cache_dir=cdir,
                source_override="// version 1\n",
            )
            self.assertEqual(b1_cached, b1)
            self.assertEqual(len(compile_calls), 1)

            # Editing source invalidates cache and compiles new hash-keyed binary
            b2 = _find_or_build_prober(
                "fabrictune-test-probe",
                "tcp_probe.c",
                _fake_compile,
                cache_dir=cdir,
                source_override="// version 2\n",
            )
            self.assertIsNotNone(b2)
            assert b2 is not None
            sha2 = hashlib.sha256(b"// version 2\n").hexdigest()[:16]
            self.assertEqual(b2.name, f"fabrictune-test-probe_{sha2}")
            self.assertNotEqual(b1, b2)
            self.assertEqual(len(compile_calls), 2)

            # Unsafe permissions (group/world writable) on cached binary or dir must fail closed
            os.chmod(b2, 0o777)
            with self.assertRaises(PermissionError):
                verify_prober_path_safety(b2, expect_dir=False)
            with self.assertRaises(PermissionError):
                _find_or_build_prober(
                    "fabrictune-test-probe",
                    "tcp_probe.c",
                    _fake_compile,
                    cache_dir=cdir,
                    source_override="// version 2\n",
                )
            os.chmod(b2, 0o700)

            # Prebuilt binary SHA-256 verification: valid hash succeeds, tampered hash raises ValueError
            pre_dir = Path(td) / "prebuilt"
            pre_dir.mkdir(mode=0o700)
            pre_bin = pre_dir / "fabrictune-test-probe"
            pre_bin.write_bytes(b"#!/bin/sh\necho prebuilt\n")
            os.chmod(pre_bin, 0o700)
            good_sha = hashlib.sha256(pre_bin.read_bytes()).hexdigest()

            found = _find_or_build_prober(
                "fabrictune-test-probe",
                "tcp_probe.c",
                _fake_compile,
                prebuilt_dirs=[pre_dir],
                prebuilt_sha256={"fabrictune-test-probe": good_sha},
            )
            self.assertEqual(found, pre_bin)

            with self.assertRaises(ValueError):
                _find_or_build_prober(
                    "fabrictune-test-probe",
                    "tcp_probe.c",
                    _fake_compile,
                    prebuilt_dirs=[pre_dir],
                    prebuilt_sha256={"fabrictune-test-probe": "0" * 64},
                )

            # Group-writable prebuilt binary must be rejected
            os.chmod(pre_bin, 0o775)
            with self.assertRaises(PermissionError):
                _find_or_build_prober(
                    "fabrictune-test-probe",
                    "tcp_probe.c",
                    _fake_compile,
                    prebuilt_dirs=[pre_dir],
                    prebuilt_sha256={"fabrictune-test-probe": good_sha},
                )

    def test_dual_path_tflops_and_grouped_gemm_occupancy_schema(self) -> None:
        base = load_hardware_receipt("apple_m5_ultra_80c")
        self.assertIsNotNone(base)
        assert base is not None

        # Valid M5 dual-path receipt with grouped-GEMM occupancy
        m5 = copy.deepcopy(base)
        m5["ceilings"]["tflops_by_path"] = {
            "nax_supported": True,
            "simdgroup": {"fp16": 32.2, "bf16": 28.9},
            "matmul2d_nax": {"fp16": 120.5, "bf16": 118.2},
        }
        m5["ceilings"]["grouped_gemm_occupancy"] = {
            "shape": {
                "num_experts": 256,
                "topk": 8,
                "hidden": 2048,
                "inter": 512,
                "dtype": "bf16",
                "weight_pool_experts": 192,
            },
            "points": {
                "m_128": {"m_total": 128, "rows_per_expert": 4.0, "simdgroup_tflops": 3.5, "matmul2d_nax_tflops": 3.9, "active_tflops": 3.9},
                "m_512": {"m_total": 512, "rows_per_expert": 16.0, "simdgroup_tflops": 12.1, "matmul2d_nax_tflops": 15.2, "active_tflops": 15.2},
                "m_2048": {"m_total": 2048, "rows_per_expert": 64.0, "simdgroup_tflops": 21.0, "matmul2d_nax_tflops": 52.4, "active_tflops": 52.4},
            },
        }
        self.assertEqual(validate_hardware_receipt(m5), [])

        # Valid pre-M5 fallback (e.g. M4 Pro: nax_supported=False, matmul2d_nax=None)
        m4 = copy.deepcopy(base)
        m4["ceilings"]["tflops_by_path"] = {
            "nax_supported": False,
            "simdgroup": {"fp16": 7.95, "bf16": 7.06},
            "matmul2d_nax": None,
        }
        m4["ceilings"]["grouped_gemm_occupancy"] = {
            "shape": {
                "num_experts": 256,
                "topk": 8,
                "hidden": 2048,
                "inter": 512,
                "dtype": "bf16",
                "weight_pool_experts": 192,
            },
            "points": {
                "m_128": {"m_total": 128, "rows_per_expert": 4.0, "simdgroup_tflops": 1.1, "matmul2d_nax_tflops": None, "active_tflops": 1.1},
            },
        }
        self.assertEqual(validate_hardware_receipt(m4), [])

        # Fail closed when nax_supported=False yet matmul2d_nax is non-null
        bad_nax_false = copy.deepcopy(m4)
        bad_nax_false["ceilings"]["tflops_by_path"]["matmul2d_nax"] = {"fp16": 50.0, "bf16": 50.0}
        self.assertTrue(validate_hardware_receipt(bad_nax_false))

        # Fail closed when nax_supported=True yet matmul2d_nax is null
        bad_nax_true = copy.deepcopy(m5)
        bad_nax_true["ceilings"]["tflops_by_path"]["matmul2d_nax"] = None
        self.assertTrue(validate_hardware_receipt(bad_nax_true))

        # Fail closed when grouped_gemm_occupancy has non-positive tflops
        bad_gg = copy.deepcopy(m5)
        bad_gg["ceilings"]["grouped_gemm_occupancy"]["points"]["m_128"]["active_tflops"] = 0.0
        self.assertTrue(validate_hardware_receipt(bad_gg))

    def test_cuda_tflops_by_path_grouped_occupancy_and_host_calibration(self) -> None:
        from fabrictune.hw_probe import load_host_calibration

        rtx = load_hardware_receipt("nvidia_rtx_pro_6000_maxq")
        self.assertIsNotNone(rtx)
        assert rtx is not None
        self.assertEqual(validate_hardware_receipt(rtx), [])
        tbp = rtx["ceilings"]["tflops_by_path"]
        self.assertTrue(tbp["cublaslt_supported"])
        self.assertGreater(tbp["ptx_tc"]["bf16"], 400.0)
        self.assertGreater(tbp["ptx_tc"]["fp8"], 800.0)
        self.assertGreater(tbp["cublaslt_dense"]["bf16"], 250.0)
        self.assertGreater(tbp["cublaslt_dense"]["fp8"], 550.0)

        pts = rtx["ceilings"]["grouped_gemm_occupancy"]["points"]
        for k in ("m_128", "m_512", "m_2048", "m_8192"):
            self.assertIn(k, pts)
        self.assertLess(pts["m_128"]["active_tflops"], pts["m_512"]["active_tflops"])
        self.assertLess(pts["m_512"]["active_tflops"], pts["m_2048"]["active_tflops"])
        self.assertLess(pts["m_2048"]["active_tflops"], pts["m_8192"]["active_tflops"])

        # Fail closed when cublaslt_supported=False yet cublaslt_dense is non-null
        bad_clt_false = copy.deepcopy(rtx)
        bad_clt_false["ceilings"]["tflops_by_path"]["cublaslt_supported"] = False
        self.assertTrue(validate_hardware_receipt(bad_clt_false))

        # Fail closed when cublaslt_supported=True yet cublaslt_dense is null
        bad_clt_true = copy.deepcopy(rtx)
        bad_clt_true["ceilings"]["tflops_by_path"]["cublaslt_dense"] = None
        self.assertTrue(validate_hardware_receipt(bad_clt_true))

        # Valid fallback when cublaslt_supported=False and cublaslt_dense=None
        ok_no_clt = copy.deepcopy(rtx)
        ok_no_clt["ceilings"]["tflops_by_path"]["cublaslt_supported"] = False
        ok_no_clt["ceilings"]["tflops_by_path"]["cublaslt_dense"] = None
        self.assertEqual(validate_hardware_receipt(ok_no_clt), [])

        cal = load_host_calibration()
        self.assertIn("nvidia_rtx_pro_6000_maxq", cal["hosts"])
        self.assertIn("apple_m5_ultra_80c", cal["hosts"])
        self.assertIn("apple_m5_max_40c", cal["hosts"])

    def test_cuda_large_pool_footprint_contract_and_cmd_builder(self) -> None:
        rtx = load_hardware_receipt("nvidia_rtx_pro_6000_maxq")
        self.assertIsNotNone(rtx)
        assert rtx is not None
        self.assertEqual(rtx["verification"]["probe_footprint_mib"], 1440.0)
        self.assertEqual(rtx["verification"]["core_probe_footprint_mib"], 448.8828)
        self.assertTrue(rtx["ceilings"]["grouped_gemm_occupancy"]["large_pool_opt_in"])
        self.assertEqual(rtx["ceilings"]["grouped_gemm_occupancy"]["stage_footprint_mib"], 1440.0)
        self.assertEqual(validate_hardware_receipt(rtx), [])

        # large_pool_opt_in=True with weight_pool_experts=256 MUST reject misreported <= 512 MiB footprint
        bad_under = copy.deepcopy(rtx)
        bad_under["verification"]["probe_footprint_mib"] = 448.88
        self.assertTrue(validate_hardware_receipt(bad_under))

        # large_pool_opt_in=False (or absent) with NVIDIA weight_pool_experts=256 MUST fail closed
        bad_no_opt = copy.deepcopy(rtx)
        bad_no_opt["ceilings"]["grouped_gemm_occupancy"]["large_pool_opt_in"] = False
        bad_no_opt["verification"]["probe_footprint_mib"] = 448.88
        self.assertTrue(validate_hardware_receipt(bad_no_opt))

        # Standard receipt (large_pool_opt_in=False, pool=64) accepts <= 512 and rejects > 512
        std_nv = copy.deepcopy(rtx)
        std_nv["ceilings"]["grouped_gemm_occupancy"]["large_pool_opt_in"] = False
        std_nv["ceilings"]["grouped_gemm_occupancy"]["stage_footprint_mib"] = 384.0
        std_nv["ceilings"]["grouped_gemm_occupancy"]["shape"]["weight_pool_experts"] = 64
        std_nv["verification"]["probe_footprint_mib"] = 448.88
        self.assertEqual(validate_hardware_receipt(std_nv), [])
        std_nv["verification"]["probe_footprint_mib"] = 600.0
        self.assertTrue(validate_hardware_receipt(std_nv))

        # Transitional NVIDIA pool band (65..87 experts) fits <= 512 MiB without large_pool_opt_in,
        # while > 87 experts (e.g. 88) MUST require large_pool_opt_in=True.
        band_nv = copy.deepcopy(rtx)
        band_nv["ceilings"]["grouped_gemm_occupancy"]["large_pool_opt_in"] = False
        band_nv["ceilings"]["grouped_gemm_occupancy"]["stage_footprint_mib"] = 490.0
        band_nv["ceilings"]["grouped_gemm_occupancy"]["shape"]["weight_pool_experts"] = 87
        band_nv["verification"]["probe_footprint_mib"] = 500.0
        self.assertEqual(validate_hardware_receipt(band_nv), [])
        band_nv["ceilings"]["grouped_gemm_occupancy"]["shape"]["weight_pool_experts"] = 88
        self.assertTrue(validate_hardware_receipt(band_nv))

        # NVIDIA occupancy receipts MUST declare weight_pool_experts, large_pool_opt_in, and stage_footprint_mib
        for req_field in ("large_pool_opt_in", "stage_footprint_mib"):
            miss = copy.deepcopy(rtx)
            miss["ceilings"]["grouped_gemm_occupancy"].pop(req_field, None)
            self.assertTrue(validate_hardware_receipt(miss), f"Missing {req_field} must fail validation")
        miss_wpe = copy.deepcopy(rtx)
        miss_wpe["ceilings"]["grouped_gemm_occupancy"]["shape"].pop("weight_pool_experts", None)
        self.assertTrue(validate_hardware_receipt(miss_wpe))

        # CUDA CLI builder plumbs --pool-experts and --allow-large-pool and rejects > 64 without opt-in
        self.assertEqual(
            build_cuda_probe_cmd("/bin/probe", pool_experts=64),
            ["/bin/probe", "--device", "0", "--nvme-dir", "/tmp", "--pool-experts", "64"],
        )
        self.assertEqual(
            build_cuda_probe_cmd("/bin/probe", skip_nvme=True, pool_experts=256, allow_large_pool=True),
            ["/bin/probe", "--device", "0", "--nvme-dir", "/tmp", "--skip-nvme", "--pool-experts", "256", "--allow-large-pool"],
        )
        with self.assertRaises(ValueError):
            build_cuda_probe_cmd("/bin/probe", pool_experts=256)
        with self.assertRaises(ValueError):
            probe_cuda_silicon(pool_experts=256)


if __name__ == "__main__":
    unittest.main()
