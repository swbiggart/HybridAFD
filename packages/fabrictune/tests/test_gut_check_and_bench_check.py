# SPDX-License-Identifier: Apache-2.0
"""Tests for Layer 1 silicon & link Gut-Check and Layer 3 symmetric post-benchmark check."""
from __future__ import annotations

import copy
import unittest

from fabrictune.bench_check import compare_benchmark_vs_prediction
from fabrictune.gut_check import check_link_health, check_silicon_health
from fabrictune.hw_probe import load_hardware_receipt


class TestGutCheckAndBenchCheck(unittest.TestCase):
    def test_silicon_healthy_degraded_and_unknown_sku(self) -> None:
        base = load_hardware_receipt("apple_m5_ultra_80c")
        self.assertIsNotNone(base)
        assert base is not None

        # Healthy (>= 85% DRAM and compute)
        live_ok = copy.deepcopy(base)
        live_ok["ceilings"]["dram_floor_GB_s"] *= 0.96
        res_ok = check_silicon_health(live_ok)
        self.assertEqual(res_ok["status"], "OK")
        self.assertTrue(res_ok["ok"])
        self.assertFalse(res_ok["strict_fail"])

        # Degraded (< 85% DRAM) with macOS Low Power Mode root cause
        live_bad = copy.deepcopy(base)
        live_bad["ceilings"]["dram_floor_GB_s"] *= 0.70
        live_bad["provenance"]["low_power_mode"] = True
        live_bad["provenance"]["iogpu_wired_limit_mb"] = 1024
        res_warn = check_silicon_health(live_bad, strict=False)
        self.assertEqual(res_warn["status"], "WARN")
        self.assertTrue(res_warn["ok"])
        self.assertTrue(any("Low Power Mode" in d for d in res_warn["diagnostics"]))
        self.assertTrue(any("wired_limit_mb=1024" in d for d in res_warn["diagnostics"]))

        res_strict = check_silicon_health(live_bad, strict=True)
        self.assertEqual(res_strict["status"], "WARN")
        self.assertFalse(res_strict["ok"])
        self.assertTrue(res_strict["strict_fail"])

        # NVIDIA power-limit + ECC diagnostic
        nv_base = load_hardware_receipt("nvidia_rtx_pro_6000_maxq")
        assert nv_base is not None
        nv_bad = copy.deepcopy(nv_base)
        nv_bad["ceilings"]["dram_floor_GB_s"] *= 0.75
        nv_bad["provenance"]["power_limit_w"] = 200.0
        nv_bad["provenance"]["ecc_enabled"] = True
        res_nv = check_silicon_health(nv_bad, strict=False)
        self.assertEqual(res_nv["status"], "WARN")
        self.assertTrue(any("power limit" in d.lower() for d in res_nv["diagnostics"]))
        self.assertTrue(any("ECC" in d for d in res_nv["diagnostics"]))

        # Unknown SKU -> INFO (never fails even under strict=True)
        unknown = copy.deepcopy(base)
        unknown["sku_id"] = "vendor_custom_99c"
        res_info = check_silicon_health(unknown, strict=True)
        self.assertEqual(res_info["status"], "INFO")
        self.assertTrue(res_info["ok"])
        self.assertIn("fabrictune probe --export", res_info["export_hint"])

    def test_link_health_thresholds_and_misbinds(self) -> None:
        # Healthy switched 10GbE (RTT 420 us <= max(2*180, 600)=600 us floor, BW 1.05 >= 0.80 * 1.15)
        healthy = {
            "rtt_p50_us": 420.0,
            "jitter_iqr_us": 15.0,
            "bw_bidir_GB_s": 1.05,
            "probe_backend": "native_c",
            "nic": {"iface": "eth0", "media": "wired", "mtu": 1500, "is_wifi": False},
        }
        r_ok = check_link_health(healthy, "10gbe", peer_nic={"iface": "en0", "media": "wired", "mtu": 1500})
        self.assertEqual(r_ok["status"], "OK")
        self.assertEqual(r_ok["max_healthy_rtt_us"], 600.0)
        self.assertEqual(r_ok["misbinds"], [])

        # Exact §4.3 RTT threshold for non-10gbe class: 80g_tb5 -> 2.0 * 85.0 = 170.0 us (NOT 250.0!)
        tb5_slow = {
            "rtt_p50_us": 200.0,
            "jitter_iqr_us": 5.0,
            "bw_bidir_GB_s": 6.40,
            "probe_backend": "native_c",
            "nic": {"iface": "bridge0", "media": "thunderbolt", "mtu": 1500, "is_wifi": False},
        }
        r_tb5 = check_link_health(tb5_slow, "80g_tb5")
        self.assertEqual(r_tb5["max_healthy_rtt_us"], 170.0)
        self.assertEqual(r_tb5["status"], "WARN")
        self.assertTrue(any("exceeds 80g_tb5 ceiling" in d for d in r_tb5["diagnostics"]))

        # Missing bw_bidir_GB_s (None) must NOT be coerced to 0.0 or trigger hard floor / 1000mbps fallback
        rtt_only = {
            "rtt_p50_us": 150.0,
            "jitter_iqr_us": 10.0,
            "bw_bidir_GB_s": None,
            "probe_backend": "native_c",
            "nic": {"iface": "eth0", "media": "wired", "mtu": 1500, "is_wifi": False},
        }
        r_nobw = check_link_health(rtt_only, "10gbe")
        self.assertEqual(r_nobw["status"], "OK")
        self.assertIsNone(r_nobw["bw_ratio"])
        self.assertFalse(r_nobw["suboptimal_fabric"])
        self.assertEqual(r_nobw["misbinds"], [])

        # Wi-Fi misbind + asymmetric MTU
        wifi_probe = {
            "rtt_p50_us": 2400.0,
            "jitter_iqr_us": 650.0,
            "bw_bidir_GB_s": 0.08,
            "probe_backend": "native_c",
            "nic": {"iface": "wlan0", "media": "wifi", "mtu": 1500, "is_wifi": True},
        }
        r_wifi = check_link_health(
            wifi_probe,
            "10gbe",
            peer_nic={"iface": "en0", "media": "wired", "mtu": 9000},
            require_wired=True,
        )
        self.assertEqual(r_wifi["status"], "WARN")
        self.assertTrue(r_wifi["suboptimal_fabric"])
        self.assertIn("wifi_misbind", r_wifi["misbinds"])
        self.assertIn("1000mbps_cable_fallback", r_wifi["misbinds"])
        self.assertIn("asymmetric_mtu", r_wifi["misbinds"])

        # macOS DriverKit-AppleEthernetMLX5 MTU 2034 ceiling <-> Linux jumbo 9000 is valid via TCP MSS clamping
        mlx5_probe = {
            "rtt_p50_us": 85.0,
            "jitter_iqr_us": 6.0,
            "bw_bidir_GB_s": 2.7,
            "probe_backend": "native_c",
            "nic": {"iface": "enp1s0f0np0", "media": "wired", "mtu": 9000, "is_wifi": False},
        }
        r_mlx5 = check_link_health(
            mlx5_probe,
            "tb5_pcie_100gbe",
            peer_nic={"iface": "en12", "media": "wired", "mtu": 2034},
            strict=True,
            require_wired=True,
        )
        self.assertEqual(r_mlx5["status"], "OK")
        self.assertTrue(r_mlx5["ok"])
        self.assertFalse(r_mlx5["strict_fail"])
        self.assertFalse(r_mlx5["suboptimal_fabric"])
        self.assertEqual(r_mlx5["misbinds"], [])
        self.assertEqual(r_mlx5["diagnostics"], [])
        self.assertTrue(any("2034" in n and "9000" in n for n in r_mlx5["notes"]))

        # Reverse direction (local=2034, peer=9000) is also valid
        mlx5_local = {
            "rtt_p50_us": 82.0,
            "jitter_iqr_us": 5.0,
            "bw_bidir_GB_s": 2.8,
            "probe_backend": "native_c",
            "nic": {"iface": "en12", "media": "wired", "mtu": 2034, "is_wifi": False},
        }
        r_mlx5_rev = check_link_health(
            mlx5_local,
            "tb5_pcie_100gbe",
            peer_nic={"iface": "enp1s0f0np0", "media": "wired", "mtu": 9000},
            strict=True,
        )
        self.assertEqual(r_mlx5_rev["status"], "OK")
        self.assertEqual(r_mlx5_rev["misbinds"], [])

        # Still flag 2034 <-> 1500 (peer < 2034 is genuine asymmetric MTU, not jumbo switch)
        r_asym_1500 = check_link_health(
            mlx5_local,
            "tb5_pcie_100gbe",
            peer_nic={"iface": "enp1s0f0np0", "media": "wired", "mtu": 1500},
        )
        self.assertIn("asymmetric_mtu", r_asym_1500["misbinds"])
        self.assertEqual(r_asym_1500["status"], "WARN")

        # Healthy native 100gbe and 25gbe link checks
        r_100g = check_link_health(
            {
                "rtt_p50_us": 58.0,
                "jitter_iqr_us": 3.0,
                "bw_bidir_GB_s": 10.5,
                "probe_backend": "native_c",
                "nic": {"iface": "enp1s0f0np0", "media": "wired", "mtu": 9000, "is_wifi": False},
            },
            "100gbe",
            peer_nic={"iface": "enp1s0f0np0", "media": "wired", "mtu": 9000},
            strict=True,
        )
        self.assertEqual(r_100g["status"], "OK")
        self.assertEqual(r_100g["misbinds"], [])

        r_25g = check_link_health(
            {
                "rtt_p50_us": 92.0,
                "jitter_iqr_us": 5.0,
                "bw_bidir_GB_s": 2.6,
                "probe_backend": "native_c",
                "nic": {"iface": "enp1s0f0", "media": "wired", "mtu": 9000, "is_wifi": False},
            },
            "25gbe",
            peer_nic={"iface": "enp1s0f0", "media": "wired", "mtu": 9000},
            strict=True,
        )
        self.assertEqual(r_25g["status"], "OK")
        self.assertEqual(r_25g["misbinds"], [])

    def test_bench_check_symmetric_bands_skip_if_absent_and_culprits(self) -> None:
        predicted = {
            "schema": "fabrictune.predicted_benchmark.v1",
            "source": "predicted",
            "calibration_tier": "lock_digest",
            "decode_c1": {
                "base": {"tok_s": 100.0, "band_pct": 12.0},
                "speculative": {"tok_s": 180.0, "band_pct": 18.0, "accept_prior": 2.0, "accept_band_pct": 12.0},
            },
            "decode_batch": {"4": {"tok_s": 240.0, "band_pct": 22.0}},
            "prefill": [
                {
                    "prompt_tokens": 8192,
                    "cold_tok_s": 4000.0,
                    "cold_ttft_s": 2.048,
                    "band_pct": 22.0,
                    "warm_ttft_s": 0.4,
                    "warm_band_pct": 25.0,
                }
            ],
            "node_memory_gib": {
                "node0": {"device_peak_gib": 40.0, "host_rss_gib": 6.0, "band_pct": 4.0}
            },
        }

        # Within 1.25 * 12% = 15% (112 tok/s -> +12% OK); missing optional fields skipped cleanly
        res_ok = compare_benchmark_vs_prediction(
            {"decode_c1_base_tok_s": 112.0},
            predicted,
        )
        self.assertEqual(res_ok["status"], "OK")
        self.assertIn("decode_c1.speculative", res_ok["skipped_fields"])
        self.assertIn("node_memory_gib.node0", res_ok["skipped_fields"])

        # Symmetric warning: BOTH -20% (below) AND +20% (above) trigger WARN (> 15% threshold)
        res_low = compare_benchmark_vs_prediction(
            {"decode_c1_base_tok_s": 80.0, "node_memory_gib": {"node0": {"device_peak_gib": 43.0}}},
            predicted,
            telemetry={"swap_used_mb": 256.0, "low_power_mode": True, "tuning_sha256": "aaa", "expected_tuning_sha256": "bbb"},
        )
        self.assertEqual(res_low["status"], "WARN")
        self.assertEqual(res_low["warning_count"], 2)
        culprit_codes = [c["code"] for c in res_low["ranked_culprits"]]
        self.assertEqual(culprit_codes[0], "os_swap_active")
        self.assertIn("low_power_mode", culprit_codes)
        self.assertIn("tuning_digest_mismatch", culprit_codes)

        res_high = compare_benchmark_vs_prediction(
            {"decode_c1_base_tok_s": 120.0},
            predicted,
        )
        self.assertEqual(res_high["status"], "WARN")


if __name__ == "__main__":
    unittest.main()
