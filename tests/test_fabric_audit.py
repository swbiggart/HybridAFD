# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v0.2.1 high-speed Ethernet support:
  - Read-only `cli/fabric_audit.py` (macOS + Linux fixtures, zero sudo)
  - `cli/afd_adapter.py` macOS speed/mlx5 parsing & link class mapping
  - `worker_cmd` / `serve_cmd` 25GbE & 100GbE topology aliases
  - `monitor_cmd` & `dashboard/card_svg.py` honest speed rendering
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_FT_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if _FT_SRC.is_dir() and str(_FT_SRC) not in sys.path:
    sys.path.insert(0, str(_FT_SRC))

from cli.afd_adapter import (  # noqa: E402
    build_offline_cluster_and_fabric,
    detect_macos_mlx5_ifaces,
    parse_macos_link_gbps,
)
from cli.errors import HybridAFDError  # noqa: E402
from cli.fabric_audit import (  # noqa: E402
    MACOS_MLX5_MAX_MTU,
    audit_linux_snapshot,
    audit_macos_snapshot,
    format_fabric_audit_human,
    parse_ethtool_coalesce,
    parse_ethtool_ring,
    parse_macos_ifconfig,
    parse_macos_thunderbolt_profiler,
    run_fabric_audit,
)
from cli.main import build_parser, help_json_payload  # noqa: E402
import cli.monitor_cmd as mon  # noqa: E402
from cli.serve_cmd import run_serve_cmd  # noqa: E402
from cli.tune_cmd import _infer_link_class, format_tune_human, run_tune_cmd  # noqa: E402
from cli.worker_cmd import run_worker_cmd  # noqa: E402
try:
    from dashboard.card_svg import _classify_link  # noqa: E402
except ImportError:
    _classify_link = None  # dashboard/ is lab-only and excluded from public exports


MACOS_TB_JSON_DEGRADED_40G = json.dumps(
    {
        "SPThunderboltDataType": [
            {
                "_name": "thunderbolt_bus_0",
                "receptacle_1_tag": {"current_speed_key": "Up to 40 Gb/s x1"},
                "_items": [
                    {
                        "_name": "Mercury Helios 5S",
                        "device_name_key": "Mercury Helios 5S",
                        "vendor_name_key": "OWC",
                        "receptacle_1_tag": {
                            "current_speed_key": "Up to 40 Gb/s x1",
                            "speed_key": "Up to 80 Gb/s x1",
                        },
                    }
                ],
            }
        ]
    }
)

MACOS_TB_TEXT_HEALTHY_80G = """Thunderbolt/USB4:

    Thunderbolt/USB4 Bus 0:

      Vendor Name: Apple Inc.
      Device Name: Mac Studio

        Mercury Helios 5S:

          Vendor Name: OWC
          Device Name: Mercury Helios 5S
          Mode: Thunderbolt 5
          Receptacle 1:
            Current Speed: Up to 80 Gb/s x1
            Speed: Up to 80 Gb/s x1
"""

MACOS_IFCONFIG_MLX5_1500 = """lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 198.51.100.10 netmask 0xffffff00 broadcast 198.51.100.255
\tmedia: autoselect (10Gbase-T <full-duplex>)
\tstatus: active
en12: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 203.0.113.2 netmask 0xfffffffc broadcast 203.0.113.3
\tmedia: autoselect (100GBase-CR4 <full-duplex>)
\tstatus: active
"""

MACOS_IFCONFIG_MLX5_2034 = MACOS_IFCONFIG_MLX5_1500.replace("en12: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500", "en12: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 2034")

MACOS_IOREG_MLX5 = """+-o AppleEthernetMLX5  <class IOUserService, id 0x100001234, registered>
  +-o IOUserNetworkEthernet  <class IOUserNetworkEthernet, id 0x100001235>
    {
      "BSD Name" = "en12"
      "IOMaxPacketSize" = 2034
    }
"""

LINUX_ETHTOOL_C_BAD = """Coalesce parameters for enp1s0f0np0:
Adaptive RX: on  TX: on
stats-block-usecs: 0
sample-interval: 0
pkt-rate-low: 0
pkt-rate-high: 0

rx-usecs: 8
rx-frames: 128
tx-usecs: 8
tx-frames: 128
"""

LINUX_ETHTOOL_C_GOOD = """Coalesce parameters for enp1s0f0np0:
Adaptive RX: off  TX: off
rx-usecs: 0
rx-frames: 0
tx-usecs: 0
tx-frames: 0
"""

LINUX_ETHTOOL_G_BAD = """Ring parameters for enp1s0f0np0:
Pre-set maximums:
RX:		8192
RX Mini:	n/a
RX Jumbo:	n/a
TX:		8192
Current hardware settings:
RX:		1024
RX Mini:	n/a
RX Jumbo:	n/a
TX:		1024
"""

LINUX_ETHTOOL_G_GOOD = """Ring parameters for enp1s0f0np0:
Pre-set maximums:
RX:		8192
TX:		8192
Current hardware settings:
RX:		4096
TX:		4096
"""


class _FakeProc:
    def __init__(self, rc: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = rc
        self.stdout = stdout
        self.stderr = stderr


class TestFabricAuditAndHighSpeedNetworking(unittest.TestCase):
    def test_macos_link_speed_parser_case_insensitive(self) -> None:
        cases = (
            ("media: autoselect (100GBase-CR4 <full-duplex>)", 100.0),
            ("media: autoselect (100Gbase-SR4 <full-duplex>)", 100.0),
            ("media: autoselect (50GBase-CR2 <full-duplex>)", 50.0),
            ("media: autoselect (40Gbase-CR4 <full-duplex>)", 40.0),
            ("media: autoselect (40GBase-SR4 <full-duplex>)", 40.0),
            ("media: autoselect (25GBase-CR <full-duplex>)", 25.0),
            ("media: autoselect (25Gbase-SR <full-duplex>)", 25.0),
            ("media: autoselect (10Gbase-T <full-duplex>)", 10.0),
            ("media: autoselect (10GBase-SR <full-duplex>)", 10.0),
            ("media: autoselect (2500base-T <full-duplex>)", 2.5),
            ("media: autoselect (1000baseT <full-duplex>)", 1.0),
            ("media: autoselect (none)", 0.0),
        )
        for line, expected in cases:
            self.assertEqual(parse_macos_link_gbps(line), expected, line)
        self.assertEqual(detect_macos_mlx5_ifaces(MACOS_IOREG_MLX5), {"en12"})

    def test_offline_cluster_link_class_mapping(self) -> None:
        # 100 Gbps on Apple Silicon maps to tb5_pcie_100gbe by default
        _c, links_tb5, _t = build_offline_cluster_and_fabric(vram_gib=96.0, mac_ram_gib=256.0, link_gbps=100.0)
        self.assertEqual(links_tb5[0]["link_class"], "tb5_pcie_100gbe")
        self.assertEqual(links_tb5[0]["rtt_p50_us"], 85.0)
        self.assertEqual(links_tb5[0]["bw_bidir_GB_s"], 2.8)

        # Explicit --link-class 100gbe / tb5_pcie_100gbe / 25gbe
        for lcls, exp_rtt, exp_bw in (
            ("100gbe", 60.0, 11.0),
            ("tb5_pcie_100gbe", 85.0, 2.8),
            ("25gbe", 95.0, 2.8),
        ):
            _c, links, _t = build_offline_cluster_and_fabric(vram_gib=96.0, mac_ram_gib=256.0, link_class=lcls)
            self.assertEqual(links[0]["link_class"], lcls)
            self.assertEqual(links[0]["rtt_p50_us"], exp_rtt)
            self.assertEqual(links[0]["bw_bidir_GB_s"], exp_bw)

        # Speed ladder mapping without explicit link_class
        for gbps, expected in ((80.0, "80g_tb5"), (40.0, "40g_usb4"), (25.0, "25gbe"), (10.0, "10gbe"), (2.5, "2.5gbe"), (1.0, "1gbe")):
            _c, links, _t = build_offline_cluster_and_fabric(vram_gib=96.0, mac_ram_gib=256.0, link_gbps=gbps)
            self.assertEqual(links[0]["link_class"], expected, f"link_gbps={gbps}")

        # _infer_link_class recognizes mlx5 / 100gbe / 25gbe cleanly
        self.assertEqual(
            _infer_link_class(
                {"link_gbps": 100.0, "mtu": 9000},
                {"link_gbps": 100.0, "mtu": 2034, "driver": "AppleEthernetMLX5", "is_tb5_pcie": True},
                2.8,
            ),
            "tb5_pcie_100gbe",
        )
        self.assertEqual(
            _infer_link_class({"link_gbps": 100.0, "mtu": 9000}, {"link_gbps": 100.0, "mtu": 9000}, 10.5),
            "100gbe",
        )
        self.assertEqual(
            _infer_link_class({"link_gbps": 25.0, "mtu": 9000}, {"link_gbps": 25.0, "mtu": 9000}, 2.7),
            "25gbe",
        )

    def test_macos_fabric_audit_flags_40g_cable_mtu_and_sysctls(self) -> None:
        tb_devs = parse_macos_thunderbolt_profiler(MACOS_TB_JSON_DEGRADED_40G)
        self.assertEqual(len(tb_devs), 1)
        self.assertEqual(tb_devs[0]["name"], "Mercury Helios 5S")
        self.assertEqual(tb_devs[0]["current_speed_gbps"], 40.0)
        self.assertTrue(tb_devs[0]["is_tb5_capable"])

        ifaces = parse_macos_ifconfig(MACOS_IFCONFIG_MLX5_1500)
        self.assertEqual(ifaces["en12"]["link_gbps"], 100.0)
        self.assertEqual(ifaces["en12"]["mtu"], 1500)

        untuned_sysctls = {
            "kern.ipc.maxsockbuf": 8388608,
            "net.inet.tcp.sendspace": 131072,
            "net.inet.tcp.recvspace": 131072,
            "net.inet.tcp.autosndbufmax": 4194304,
            "net.inet.tcp.autorcvbufmax": 4194304,
            "net.inet.tcp.delayed_ack": 3,
            "iogpu.wired_limit_mb": 4096,
        }
        res = audit_macos_snapshot(
            MACOS_TB_JSON_DEGRADED_40G,
            MACOS_IFCONFIG_MLX5_1500,
            untuned_sysctls,
            mlx5_ifaces={"en12"},
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["read_only"])
        self.assertEqual(res["iface"], "en12")
        self.assertEqual(res["status"], "WARN")
        finding_ids = {f["id"] for f in res["findings"]}
        self.assertIn("macos_tb5_cable_speed", finding_ids)
        self.assertIn("macos_mlx5_mtu", finding_ids)
        self.assertIn("macos_maxsockbuf", finding_ids)
        self.assertIn("macos_tcp_sendspace", finding_ids)
        self.assertIn("macos_tcp_recvspace", finding_ids)
        self.assertIn("macos_tcp_autosndbufmax", finding_ids)
        self.assertIn("macos_tcp_autorcvbufmax", finding_ids)
        self.assertIn("macos_tcp_delayed_ack", finding_ids)
        self.assertIn("macos_iogpu_wired_limit", finding_ids)

        rems = "\n".join(res["remediation_commands"])
        self.assertIn(f"sudo networksetup -setMTU en12 {MACOS_MLX5_MAX_MTU}", rems)
        self.assertIn("sudo sysctl -w kern.ipc.maxsockbuf=33554432", rems)
        self.assertIn("sudo sysctl -w net.inet.tcp.delayed_ack=0", rems)
        self.assertIn("sudo sysctl iogpu.wired_limit_mb=0", rems)

        human = format_fabric_audit_human(res)
        self.assertIn("read-only", human.lower())
        self.assertIn("sudo sysctl -w kern.ipc.maxsockbuf=33554432", human)

        # Tuned macOS snapshot (80 Gb/s TB5 text fixture, MTU 2034, tuned sysctls) -> OK
        tuned_sysctls = {
            "kern.ipc.maxsockbuf": 33554432,
            "net.inet.tcp.sendspace": 4194304,
            "net.inet.tcp.recvspace": 4194304,
            "net.inet.tcp.autosndbufmax": 33554432,
            "net.inet.tcp.autorcvbufmax": 33554432,
            "net.inet.tcp.delayed_ack": 0,
            "iogpu.wired_limit_mb": 0,
        }
        res_ok = audit_macos_snapshot(
            MACOS_TB_TEXT_HEALTHY_80G,
            MACOS_IFCONFIG_MLX5_2034,
            tuned_sysctls,
            mlx5_ifaces={"en12"},
        )
        self.assertEqual(res_ok["status"], "OK")
        self.assertEqual(res_ok["findings"], [])
        self.assertEqual(res_ok["remediation_commands"], [])

    def test_linux_fabric_audit_flags_coalescing_rings_and_sysctls(self) -> None:
        c_bad = parse_ethtool_coalesce(LINUX_ETHTOOL_C_BAD)
        self.assertTrue(c_bad["adaptive_rx"])
        self.assertTrue(c_bad["adaptive_tx"])
        self.assertEqual(c_bad["rx_usecs"], 8)

        g_bad = parse_ethtool_ring(LINUX_ETHTOOL_G_BAD)
        self.assertEqual(g_bad["preset_max"], {"rx": 8192, "tx": 8192})
        self.assertEqual(g_bad["current"], {"rx": 1024, "tx": 1024})

        untuned_sysctls = {
            "net.core.rmem_max": 212992,
            "net.core.wmem_max": 212992,
            "net.ipv4.tcp_rmem": "4096 131072 6291456",
            "net.ipv4.tcp_wmem": "4096 16384 4194304",
            "net.core.netdev_max_backlog": 1000,
            "net.core.busy_poll": 0,
        }
        res = audit_linux_snapshot(
            "enp1s0f0np0",
            {"speed_mbps": 100000, "mtu": 9000, "operstate": "up"},
            LINUX_ETHTOOL_C_BAD,
            LINUX_ETHTOOL_G_BAD,
            untuned_sysctls,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "WARN")
        fids = {f["id"] for f in res["findings"]}
        self.assertEqual(
            fids,
            {
                "linux_ethtool_coalesce",
                "linux_ethtool_rings",
                "linux_rmem_max",
                "linux_wmem_max",
                "linux_tcp_rmem",
                "linux_tcp_wmem",
                "linux_netdev_max_backlog",
                "linux_busy_poll",
            },
        )
        rems = "\n".join(res["remediation_commands"])
        self.assertIn("sudo ethtool -C enp1s0f0np0 adaptive-rx off adaptive-tx off rx-usecs 0 tx-usecs 0", rems)
        self.assertIn("sudo ethtool -G enp1s0f0np0 rx 4096 tx 4096", rems)
        self.assertIn("sudo sysctl -w net.core.rmem_max=33554432", rems)
        self.assertIn("sudo sysctl -w net.core.netdev_max_backlog=250000", rems)
        self.assertIn("sudo sysctl -w net.core.busy_poll=50", rems)

        # Tuned Linux snapshot -> OK
        tuned_sysctls = {
            "net.core.rmem_max": 33554432,
            "net.core.wmem_max": 33554432,
            "net.ipv4.tcp_rmem": "4096 1048576 33554432",
            "net.ipv4.tcp_wmem": "4096 1048576 33554432",
            "net.core.netdev_max_backlog": 250000,
            "net.core.busy_poll": 50,
        }
        res_ok = audit_linux_snapshot(
            "enp1s0f0np0",
            {"speed_mbps": 100000, "mtu": 9000, "operstate": "up"},
            LINUX_ETHTOOL_C_GOOD,
            LINUX_ETHTOOL_G_GOOD,
            tuned_sysctls,
        )
        self.assertEqual(res_ok["status"], "OK")
        self.assertEqual(res_ok["findings"], [])
        self.assertEqual(res_ok["remediation_commands"], [])

    def test_tune_check_fabric_cli_read_only_and_help_json(self) -> None:
        # 1. --help-json advertises --check-fabric under tune
        hj = help_json_payload()
        tune_entry = next(s for s in hj["subcommands"] if s["name"] == "tune")
        self.assertIn("--check-fabric", tune_entry.get("read_only_modes") or [])

        # 2. Parser accepts tune --check-fabric --iface en12 --json
        parser = build_parser()
        ns = parser.parse_args(["tune", "--check-fabric", "--iface", "en12", "--json"])
        self.assertTrue(ns.check_fabric)
        self.assertEqual(ns.iface, "en12")

        # 3. run_fabric_audit / run_tune_cmd never invokes sudo
        called_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **_kw: object) -> _FakeProc:
            called_cmds.append(list(cmd))
            if cmd[0] == "system_profiler":
                return _FakeProc(0, MACOS_TB_JSON_DEGRADED_40G)
            if cmd[0] == "ifconfig":
                return _FakeProc(0, MACOS_IFCONFIG_MLX5_1500)
            if cmd[0] == "ioreg":
                return _FakeProc(0, MACOS_IOREG_MLX5)
            if cmd[0] == "sysctl":
                return _FakeProc(0, "0\n" if cmd[-1] == "iogpu.wired_limit_mb" else "131072\n")
            return _FakeProc(1, "")

        res = run_fabric_audit(iface="en12", os_name="Darwin", run_fn=fake_run)
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "fabric_audit")
        self.assertTrue(all(c[0] != "sudo" for c in called_cmds))
        self.assertIn("HybridAFD Read-Only Fabric Audit", format_tune_human(res))

        # 4. --strict escalates warnings to ERR_STRICT_WARNING
        with self.assertRaises(HybridAFDError) as ctx:
            run_tune_cmd(
                SimpleNamespace(check_fabric=True, iface="en12", strict=True),
                run_fn=fake_run,
            )
        if res["findings"]:
            self.assertEqual(ctx.exception.code, "ERR_STRICT_WARNING")

    def test_cli_100gbe_and_25gbe_topology_aliases(self) -> None:
        parser = build_parser()
        for topo in ("single_100gbe", "dual_100gbe_striped", "single_25gbe", "dual_25gbe_striped"):
            ns_w = parser.parse_args(["worker", "--model", "deepseek-v41-flash", "--weights", "/tmp/w", "--link-topology", topo, "--dry-run"])
            self.assertEqual(ns_w.link_topology, topo)
            ns_s = parser.parse_args(["serve", "--model", "deepseek-v41-flash", "--weights", "/tmp/g", "--worker", "198.51.100.10:29950", "--link-topology", topo, "--dry-run"])
            self.assertEqual(ns_s.link_topology, topo)

        # Verify plan accepts new --link-class options
        for lcls in ("25gbe", "100gbe", "tb5_pcie_100gbe"):
            ns_p = parser.parse_args(["plan", "--vram", "96", "--mac-ram", "256", "--link-class", lcls])
            self.assertEqual(ns_p.link_class, lcls)

        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "ds41-mac"
            wdir.mkdir()
            (wdir / "config.json").write_text('{"model_type": "deepseek_v3"}\n', encoding="utf-8")
            from cli.catalog import Catalog as _Catalog
            rev = _Catalog.load().get_model("deepseek-v41-flash").get("upstream_revision")
            if rev:
                (wdir / ".hybridafd_revision.json").write_text(
                    json.dumps({"model": "deepseek-v41-flash", "upstream_revision": rev}),
                    encoding="utf-8",
                )
            (wdir / "model-00001-of-00001.safetensors").write_bytes(b"\x00" * 64)
            fake_wbin = Path(td) / "hybridafd-mac-worker"
            fake_wbin.write_bytes(b"#!/bin/sh\n")

            # single_100gbe -> engine single_10gbe, preserves user label in payload & serve 1-liner
            res_w = run_worker_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(wdir),
                    local_layers=20,
                    rank1_local_layers=None,
                    gpus=2,
                    bind="198.51.100.10",
                    port=29950,
                    token="secret-tok",
                    allow_peer=None,
                    unsafe_no_auth=False,
                    tuning=None,
                    binary=str(fake_wbin),
                    ep_world=2,
                    ep_rank=0,
                    link_topology="single_100gbe",
                    ep_transport="auto",
                    rdma_gid="auto",
                    rdma_peer="198.51.100.11",
                    rdma_bind=None,
                    rdma_port=29960,
                    rdma_devs=None,
                    strict=False,
                    dry_run=True,
                    json=True,
                ),
                mac_probe_fn=lambda: {"os": "Linux"},
            )
            self.assertEqual(res_w["link_topology"], "single_100gbe")
            self.assertEqual(res_w["engine_link_topology"], "single_10gbe")
            self.assertIn("--link-topology single_100gbe", res_w["gpu_serve_command"])

            # dual_100gbe_striped -> engine dual_10gbe_striped
            res_w_dual = run_worker_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(wdir),
                    local_layers=20,
                    rank1_local_layers=None,
                    gpus=2,
                    bind="198.51.100.10",
                    port=29950,
                    token="secret-tok",
                    allow_peer=None,
                    unsafe_no_auth=False,
                    tuning=None,
                    binary=str(fake_wbin),
                    ep_world=2,
                    ep_rank=0,
                    link_topology="dual_100gbe_striped",
                    ep_transport="auto",
                    rdma_gid="auto",
                    rdma_peer=None,
                    rdma_bind=None,
                    rdma_port=29960,
                    rdma_devs=None,
                    strict=False,
                    dry_run=True,
                    json=True,
                ),
                mac_probe_fn=lambda: {"os": "Linux"},
            )
            self.assertEqual(res_w_dual["link_topology"], "dual_100gbe_striped")
            self.assertEqual(res_w_dual["engine_link_topology"], "dual_10gbe_striped")
            self.assertIn("--link-topology dual_100gbe_striped --worker-peer1", res_w_dual["gpu_serve_command"])

            # serve_cmd maps dual_25gbe_striped -> AFD_LINK_TOPOLOGY=dual_10gbe_striped & single_100gbe -> single_10gbe
            gdir = Path(td) / "ds41-gpu"
            gdir.mkdir()
            (gdir / "config.json").write_text('{"model_type": "deepseek_v3"}\n', encoding="utf-8")
            if rev:
                (gdir / ".hybridafd_revision.json").write_text(
                    json.dumps({"model": "deepseek-v41-flash", "upstream_revision": rev}),
                    encoding="utf-8",
                )
            for fn in (
                "model-top.safetensors",
                "model-upper-nonrouted.safetensors",
                "model-layer-00.safetensors",
                "model-layer-19.safetensors",
                "engram-token-map.bin",
                "engram-l1-r0of1.bin",
                "engram-l14-r0of1.bin",
            ):
                (gdir / fn).write_bytes(b"\x00" * 64)
            fake_sbin = Path(td) / "hybridafd-dsv41-server"
            fake_sbin.write_bytes(b"#!/bin/sh\n")
            gpu_mock = lambda: {
                "driver_ok": True,
                "gpus": 2,
                "total_vram_gib": 192.0,
                "arch": "sm_120",
                "names": ["RTX PRO 6000", "RTX PRO 6000"],
                "link_gbps": 100.0,
            }

            res_s100 = run_serve_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(gdir),
                    local_layers=20,
                    rank1_local_layers=None,
                    gpus=2,
                    worker="198.51.100.10:29950",
                    worker_peer1=None,
                    link_topology="single_100gbe",
                    token="secret-tok",
                    host="127.0.0.1",
                    port=28130,
                    api_key=None,
                    unsafe_no_auth=False,
                    drafter=None,
                    context=None,
                    parallel=None,
                    binary=str(fake_sbin),
                    skip_worker_probe=True,
                    strict=False,
                    dry_run=True,
                    json=True,
                ),
                gpu_probe_fn=gpu_mock,
            )
            self.assertEqual(res_s100["link_topology"], "single_100gbe")
            self.assertEqual(res_s100["engine_link_topology"], "single_10gbe")
            self.assertEqual(res_s100["env"]["AFD_LINK_TOPOLOGY"], "single_10gbe")

            res_s25d = run_serve_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    weights=str(gdir),
                    local_layers=20,
                    rank1_local_layers=None,
                    gpus=2,
                    worker="198.51.100.10:29950",
                    worker_peer1="198.51.100.11:29950",
                    link_topology="dual_25gbe_striped",
                    token="secret-tok",
                    host="127.0.0.1",
                    port=28130,
                    api_key=None,
                    unsafe_no_auth=False,
                    drafter=None,
                    context=None,
                    parallel=None,
                    binary=str(fake_sbin),
                    skip_worker_probe=True,
                    strict=False,
                    dry_run=True,
                    json=True,
                ),
                gpu_probe_fn=gpu_mock,
            )
            self.assertEqual(res_s25d["link_topology"], "dual_25gbe_striped")
            self.assertEqual(res_s25d["engine_link_topology"], "dual_10gbe_striped")
            self.assertEqual(res_s25d["env"]["AFD_LINK_TOPOLOGY"], "dual_10gbe_striped")

    def test_monitor_and_card_svg_render_honest_100gbe_and_25gbe_speeds(self) -> None:
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", swap_probe_fn=lambda: None)
        cases = (
            ({"stats_schema": 1, "local_layers": 20, "link_topology": "single_100gbe"}, 100.0, "100GbE"),
            ({"stats_schema": 1, "local_layers": 20, "link_topology": "single_10gbe", "link_gbps": 100.0}, 100.0, "100GbE"),
            ({"stats_schema": 1, "local_layers": 20, "link_topology": "dual_100gbe_striped"}, 200.0, "Dual 100GbE"),
            ({"stats_schema": 1, "local_layers": 20, "link_topology": "single_25gbe"}, 25.0, "25GbE"),
            ({"stats_schema": 1, "local_layers": 20, "link_topology": "dual_25gbe_striped"}, 50.0, "Dual 25GbE"),
        )
        for st, exp_cap, exp_lbl in cases:
            f = eng.ingest(
                now_mono=1.0,
                stats=st,
                stats_ok=True,
                health=None,
                api_ok=False,
                metrics=None,
                workers={},
                once_mode=True,
            )
            self.assertEqual(f.link_cap_gbps, exp_cap, st)
            self.assertEqual(mon._link_label(f), exp_lbl, st)
            self.assertNotIn("10GbE", mon._link_label(f), st)

        # Replay of a Mac tb5_pcie_100gbe receipt must render "25G+ TB5 NIC" (never "100GbE") in monitor SVG
        hero_receipt = REPO_ROOT / "benchmarks" / "receipts" / "workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json"
        if hero_receipt.is_file():
            f_tb5 = mon.frame_from_receipt(hero_receipt)
            self.assertEqual(mon._link_label(f_tb5), "25G+ TB5 NIC")
            svg_tb5 = mon.render_monitor_svg(f_tb5)
            self.assertIn("25G+ TB5 NIC", svg_tb5)
            self.assertNotIn("100GbE", svg_tb5)

        # card_svg._classify_link never mislabels tb5_pcie_100gbe as TB5 RDMA or single_100gbe as 10GbE
        if _classify_link is not None:
            c_tb5_100 = _classify_link(
                {"from": "gpu0", "to": "mac0", "transport": "tb5_pcie_100gbe", "link_gbps": 100, "rtt_us": 85},
                {"gpu0"},
                {"mac0"},
            )
            self.assertEqual(c_tb5_100["medium"], "tb5_nic")
            self.assertEqual(c_tb5_100["short"], "25G+ TB5 NIC")
            self.assertNotIn("RDMA", c_tb5_100["short"])

            c_s100 = _classify_link(
                {"from": "gpu0", "to": "mac0", "transport": "single_100gbe"},
                {"gpu0"},
                {"mac0"},
            )
            self.assertEqual(c_s100["medium"], "eth")
            self.assertEqual(c_s100["short"], "100 GbE TCP")

            c_s25 = _classify_link(
                {"from": "gpu0", "to": "mac0", "transport": "single_25gbe"},
                {"gpu0"},
                {"mac0"},
            )
            self.assertEqual(c_s25["medium"], "eth")
            self.assertEqual(c_s25["short"], "25 GbE TCP")


if __name__ == "__main__":
    unittest.main()
