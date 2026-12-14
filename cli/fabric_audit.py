# SPDX-License-Identifier: Apache-2.0
"""Read-only local fabric audit and copy-paste remediation helper (`./hybridafd tune --check-fabric`).

Strictly read-only:
  - NEVER runs `sudo`
  - NEVER mutates sysctls, MTU, ethtool settings, or OS network configuration
  - ZERO SSH or remote commands

Inspects local macOS (Thunderbolt 5 enclosure speed, `ifconfig` media/MTU vs
`AppleEthernetMLX5` 2034 cap, TCP/Metal sysctls) or Linux (`/sys/class/net`,
`ethtool -c` interrupt coalescing, `ethtool -g` ring sizes, TCP/backlog/busy_poll
sysctls) and emits structured JSON plus exact copy-paste `sudo` commands.
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Any, Callable
from collections.abc import Mapping

from cli.afd_adapter import detect_macos_mlx5_ifaces, parse_macos_link_gbps

MACOS_MLX5_MAX_MTU = 2034

# Thresholds matching docs/HIGH_SPEED_FABRIC.md
MACOS_SYSCTL_RULES: tuple[dict[str, Any], ...] = (
    {
        "id": "macos_maxsockbuf",
        "key": "kern.ipc.maxsockbuf",
        "op": ">=",
        "target": 33554432,
        "recommended": 33554432,
        "category": "sysctl",
        "label": "Socket buffer cap",
        "fix": "sudo sysctl -w kern.ipc.maxsockbuf=33554432",
    },
    {
        "id": "macos_tcp_sendspace",
        "key": "net.inet.tcp.sendspace",
        "op": ">=",
        "target": 1048576,
        "recommended": 4194304,
        "category": "sysctl",
        "label": "TCP default send buffer",
        "fix": "sudo sysctl -w net.inet.tcp.sendspace=4194304",
    },
    {
        "id": "macos_tcp_recvspace",
        "key": "net.inet.tcp.recvspace",
        "op": ">=",
        "target": 1048576,
        "recommended": 4194304,
        "category": "sysctl",
        "label": "TCP default receive buffer",
        "fix": "sudo sysctl -w net.inet.tcp.recvspace=4194304",
    },
    {
        "id": "macos_tcp_autosndbufmax",
        "key": "net.inet.tcp.autosndbufmax",
        "op": ">=",
        "target": 16777216,
        "recommended": 33554432,
        "category": "sysctl",
        "label": "TCP auto-send buffer max",
        "fix": "sudo sysctl -w net.inet.tcp.autosndbufmax=33554432",
    },
    {
        "id": "macos_tcp_autorcvbufmax",
        "key": "net.inet.tcp.autorcvbufmax",
        "op": ">=",
        "target": 16777216,
        "recommended": 33554432,
        "category": "sysctl",
        "label": "TCP auto-receive buffer max",
        "fix": "sudo sysctl -w net.inet.tcp.autorcvbufmax=33554432",
    },
    {
        "id": "macos_tcp_delayed_ack",
        "key": "net.inet.tcp.delayed_ack",
        "op": "==",
        "target": 0,
        "recommended": 0,
        "category": "sysctl",
        "label": "TCP delayed ACK",
        "fix": "sudo sysctl -w net.inet.tcp.delayed_ack=0",
    },
    {
        "id": "macos_iogpu_wired_limit",
        "key": "iogpu.wired_limit_mb",
        "op": "==",
        "target": 0,
        "recommended": 0,
        "category": "metal",
        "label": "Metal wired memory cap",
        "fix": "sudo sysctl iogpu.wired_limit_mb=0",
    },
)

LINUX_SCALAR_SYSCTL_RULES: tuple[dict[str, Any], ...] = (
    {
        "id": "linux_rmem_max",
        "key": "net.core.rmem_max",
        "target": 33554432,
        "category": "sysctl",
        "label": "Socket receive buffer max",
        "fix": "sudo sysctl -w net.core.rmem_max=33554432",
    },
    {
        "id": "linux_wmem_max",
        "key": "net.core.wmem_max",
        "target": 33554432,
        "category": "sysctl",
        "label": "Socket send buffer max",
        "fix": "sudo sysctl -w net.core.wmem_max=33554432",
    },
    {
        "id": "linux_netdev_max_backlog",
        "key": "net.core.netdev_max_backlog",
        "target": 250000,
        "category": "sysctl",
        "label": "Netdev ingress backlog",
        "fix": "sudo sysctl -w net.core.netdev_max_backlog=250000",
    },
    {
        "id": "linux_busy_poll",
        "key": "net.core.busy_poll",
        "target": 50,
        "category": "sysctl",
        "label": "Socket busy-poll microseconds",
        "fix": "sudo sysctl -w net.core.busy_poll=50",
    },
)

LINUX_TUPLE_SYSCTL_RULES: tuple[dict[str, Any], ...] = (
    {
        "id": "linux_tcp_rmem",
        "key": "net.ipv4.tcp_rmem",
        "min_max": 33554432,
        "category": "sysctl",
        "label": "TCP receive auto-tuning max",
        "fix": 'sudo sysctl -w "net.ipv4.tcp_rmem=4096 1048576 33554432"',
    },
    {
        "id": "linux_tcp_wmem",
        "key": "net.ipv4.tcp_wmem",
        "min_max": 33554432,
        "category": "sysctl",
        "label": "TCP send auto-tuning max",
        "fix": 'sudo sysctl -w "net.ipv4.tcp_wmem=4096 1048576 33554432"',
    },
)

_TB5_ENCLOSURE_HINTS = (
    "helios 5",
    "thunderbolt 5",
    "tb5",
    "usb4 v2",
    "usb4v2",
    "80 gb/s",
    "120 gb/s",
)

_SPEED_GBPS_RX = re.compile(r"(\d+(?:\.\d+)?)\s*Gb/s", re.IGNORECASE)


def _extract_max_gbps(text: str) -> float | None:
    vals = [float(m.group(1)) for m in _SPEED_GBPS_RX.finditer(text or "")]
    return max(vals) if vals else None


def _is_tb5_device_name(name: str, extra_text: str = "") -> bool:
    blob = f"{name} {extra_text}".lower()
    return any(tok in blob for tok in _TB5_ENCLOSURE_HINTS)


# =============================================================================
# Pure-Python macOS Parsers
# =============================================================================


def parse_macos_thunderbolt_profiler(raw: str) -> list[dict[str, Any]]:
    """Parse `system_profiler SPThunderboltDataType` (JSON or plain text) into connected device records."""
    text = (raw or "").strip()
    if not text:
        return []

    devices: list[dict[str, Any]] = []
    if text.startswith("{"):
        try:
            doc = json.loads(text)
        except Exception:
            doc = None
        if isinstance(doc, dict):
            def _walk(node: Any, bus_speed: float | None = None) -> None:
                if isinstance(node, list):
                    for item in node:
                        _walk(item, bus_speed)
                    return
                if not isinstance(node, dict):
                    return
                name = str(node.get("device_name_key") or node.get("_name") or "").strip()
                vendor = str(node.get("vendor_name_key") or "").strip()
                cur_speed = None
                max_speed = None
                for k, v in node.items():
                    if isinstance(v, str):
                        kl = k.lower()
                        if "current_speed" in kl or "link_speed" in kl:
                            sp = _extract_max_gbps(v)
                            if sp is not None:
                                cur_speed = sp
                        elif "speed" in kl:
                            sp = _extract_max_gbps(v)
                            if sp is not None:
                                max_speed = max(max_speed or 0.0, sp)
                    elif isinstance(v, dict) and "receptacle" in k.lower():
                        for rk, rv in v.items():
                            if isinstance(rv, str):
                                sp = _extract_max_gbps(rv)
                                if sp is not None:
                                    if "current" in rk.lower():
                                        cur_speed = sp
                                    else:
                                        max_speed = max(max_speed or 0.0, sp)
                is_bus = "thunderbolt_bus" in name.lower() or name.lower().startswith("thunderbolt/usb4 bus")
                next_bus_speed = max_speed or cur_speed or bus_speed
                if name and not is_bus and (cur_speed is not None or max_speed is not None or vendor):
                    is_tb5 = _is_tb5_device_name(name, f"{vendor} {max_speed or ''} Gb/s") or (
                        max_speed is not None and max_speed >= 80.0
                    )
                    devices.append(
                        {
                            "name": name,
                            "vendor": vendor,
                            "current_speed_gbps": cur_speed,
                            "max_speed_gbps": max_speed,
                            "bus_speed_gbps": bus_speed,
                            "is_tb5_capable": bool(is_tb5),
                        }
                    )
                for child_key in ("_items", "SPThunderboltDataType"):
                    if child_key in node:
                        _walk(node[child_key], next_bus_speed)

            _walk(doc)
            return devices

    # Plain text `system_profiler SPThunderboltDataType` parser
    cur_dev: dict[str, Any] | None = None
    in_receptacle = False

    def _flush() -> None:
        nonlocal cur_dev
        if cur_dev and cur_dev.get("name"):
            nm = cur_dev["name"]
            if not nm.lower().startswith("thunderbolt/usb4 bus") and not nm.lower().startswith("thunderbolt bus"):
                mx = cur_dev.get("max_speed_gbps")
                cur_dev["is_tb5_capable"] = bool(
                    _is_tb5_device_name(nm, cur_dev.get("vendor", ""))
                    or (mx is not None and mx >= 80.0)
                )
                devices.append(cur_dev)
        cur_dev = None

    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        stripped = raw_line.strip()
        if stripped.endswith(":") and ":" not in stripped[:-1]:
            section = stripped[:-1].strip()
            sec_l = section.lower()
            if sec_l in ("thunderbolt/usb4", "thunderbolt"):
                continue
            if sec_l.startswith("receptacle") or sec_l.startswith("port") or sec_l.startswith("link controller"):
                in_receptacle = True
                continue
            if indent <= 8:
                _flush()
                in_receptacle = False
                cur_dev = {
                    "name": section,
                    "vendor": "",
                    "current_speed_gbps": None,
                    "max_speed_gbps": None,
                    "bus_speed_gbps": None,
                    "is_tb5_capable": False,
                }
            continue
        if cur_dev is None or ":" not in stripped:
            continue
        key, val = [p.strip() for p in stripped.split(":", 1)]
        kl = key.lower()
        if kl == "vendor name":
            cur_dev["vendor"] = val
        elif kl == "device name":
            cur_dev["name"] = val
        elif kl in ("current speed", "current link speed"):
            sp = _extract_max_gbps(val)
            if sp is not None:
                cur_dev["current_speed_gbps"] = sp
        elif kl == "speed":
            sp = _extract_max_gbps(val)
            if sp is not None:
                if in_receptacle and cur_dev["current_speed_gbps"] is None:
                    cur_dev["current_speed_gbps"] = sp
                cur_dev["max_speed_gbps"] = max(cur_dev["max_speed_gbps"] or 0.0, sp)
        elif kl == "link speed":
            sp = _extract_max_gbps(val)
            if sp is not None:
                cur_dev["current_speed_gbps"] = sp
    _flush()
    return devices


def parse_macos_ifconfig(raw: str) -> dict[str, dict[str, Any]]:
    """Parse full or single-interface macOS `ifconfig` output into per-interface metadata."""
    ifaces: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []

    def _finish() -> None:
        nonlocal cur_name, cur_lines
        if not cur_name:
            return
        block = "\n".join(cur_lines)
        m_mtu = re.search(r"\bmtu\s+(\d+)", block)
        mtu = int(m_mtu.group(1)) if m_mtu else 0
        m_status = re.search(r"^\s*status:\s*(\S+)", block, re.MULTILINE)
        status = m_status.group(1).strip().lower() if m_status else "unknown"
        m_media = re.search(r"^\s*media:\s*(.+)$", block, re.MULTILINE)
        media = m_media.group(1).strip() if m_media else ""
        m_ipv4 = re.search(r"^\s*inet\s+(\d+\.\d+\.\d+\.\d+)\b", block, re.MULTILINE)
        ipv4 = m_ipv4.group(1) if m_ipv4 else None
        link_gbps = parse_macos_link_gbps(media or block)
        ifaces[cur_name] = {
            "iface": cur_name,
            "mtu": mtu,
            "status": status,
            "media": media,
            "ipv4": ipv4,
            "link_gbps": link_gbps,
        }
        cur_name = None
        cur_lines = []

    for line in (raw or "").splitlines():
        m_hdr = re.match(r"^([A-Za-z0-9._-]+):\s+flags=", line)
        if m_hdr:
            _finish()
            cur_name = m_hdr.group(1)
            cur_lines = [line]
        elif cur_name is not None:
            cur_lines.append(line)
    _finish()
    return ifaces


def _select_macos_iface(
    ifaces: Mapping[str, Mapping[str, Any]],
    *,
    mlx5_ifaces: set[str],
    target_iface: str | None = None,
) -> str | None:
    if target_iface:
        return target_iface
    best_name: str | None = None
    best_score: tuple[int, int, float, int] = (-1, -1, -1.0, -1)
    for name, info in ifaces.items():
        if name.startswith(("lo", "utun", "awdl", "llw", "gif", "stf", "anpi", "ap")):
            continue
        is_mlx5 = 1 if name in mlx5_ifaces else 0
        is_active = 1 if info.get("status") == "active" else 0
        gbps = float(info.get("link_gbps") or 0.0)
        has_ip = 1 if info.get("ipv4") else 0
        score = (is_mlx5, is_active, gbps, has_ip)
        if score > best_score and (is_mlx5 or is_active or gbps > 0.0):
            best_score = score
            best_name = name
    return best_name


def audit_macos_snapshot(
    thunderbolt_raw: str,
    ifconfig_raw: str,
    sysctl_values: Mapping[str, int | None],
    *,
    mlx5_ifaces: set[str] | None = None,
    target_iface: str | None = None,
) -> dict[str, Any]:
    """Pure-Python macOS fabric audit from captured system_profiler, ifconfig, ioreg, and sysctl snapshots."""
    mlx5_set = set(mlx5_ifaces or set())
    ifaces = parse_macos_ifconfig(ifconfig_raw)
    tb_devices = parse_macos_thunderbolt_profiler(thunderbolt_raw)

    checks: list[dict[str, Any]] = []
    remediation: list[str] = []

    def _add_remediation(cmd: str | None) -> None:
        if cmd and cmd not in remediation:
            remediation.append(cmd)

    # 1. Thunderbolt 5 / USB4 v2 cable speed check
    tb5_checked = False
    for dev in tb_devices:
        cur_sp = dev.get("current_speed_gbps")
        if dev.get("is_tb5_capable") and cur_sp is not None:
            tb5_checked = True
            if cur_sp < 80.0:
                fix = (
                    f"# Physical cable fix: replace the {cur_sp:g} Gb/s TB4/USB4 cable on {dev['name']} "
                    "with a certified 80 Gbps / 240W Thunderbolt 5 (USB4 v2) passive cable, then re-verify: "
                    "system_profiler SPThunderboltDataType | grep -iE 'Device Name|Speed'"
                )
                checks.append(
                    {
                        "id": "macos_tb5_cable_speed",
                        "category": "thunderbolt",
                        "status": "WARN",
                        "current": f"{cur_sp:g} Gb/s ({dev['name']})",
                        "recommended": "80 Gb/s (Thunderbolt 5 / USB4 v2)",
                        "detail": (
                            f"TB5/USB4 v2 device {dev['name']!r} is linked at {cur_sp:g} Gb/s instead of 80 Gb/s "
                            "(likely an accidental 40 Gb/s TB4/USB4 cable; verify cable E-marker)."
                        ),
                        "fix_command": fix,
                    }
                )
                _add_remediation(fix)
            else:
                checks.append(
                    {
                        "id": "macos_tb5_cable_speed",
                        "category": "thunderbolt",
                        "status": "PASS",
                        "current": f"{cur_sp:g} Gb/s ({dev['name']})",
                        "recommended": ">= 80 Gb/s",
                        "detail": f"TB5/USB4 v2 enclosure {dev['name']!r} linked at full {cur_sp:g} Gb/s.",
                        "fix_command": None,
                    }
                )
    if not tb5_checked:
        checks.append(
            {
                "id": "macos_tb5_cable_speed",
                "category": "thunderbolt",
                "status": "INFO",
                "current": f"{len(tb_devices)} Thunderbolt device(s)",
                "recommended": "80 Gb/s when using TB5 PCIe enclosure",
                "detail": "No Thunderbolt 5 / USB4 v2 PCIe enclosure detected in SPThunderboltDataType.",
                "fix_command": None,
            }
        )

    # 2. Active NIC speed & MTU vs AppleEthernetMLX5 2034 cap
    iface = _select_macos_iface(ifaces, mlx5_ifaces=mlx5_set, target_iface=target_iface)
    iface_info: dict[str, Any] = dict(ifaces.get(iface, {})) if iface else {}
    is_mlx5 = bool(
        iface
        and (
            iface in mlx5_set
            or (float(iface_info.get("link_gbps") or 0.0) >= 25.0)
            or (int(iface_info.get("mtu") or 0) == MACOS_MLX5_MAX_MTU)
        )
    )
    if iface_info:
        iface_info["driver"] = "AppleEthernetMLX5" if is_mlx5 else None
        iface_info["is_mlx5"] = is_mlx5

    if not iface or not iface_info:
        checks.append(
            {
                "id": "macos_nic_link",
                "category": "nic",
                "status": "FAIL" if target_iface else "WARN",
                "current": target_iface or "none",
                "recommended": "active >= 10 GbE wired interface",
                "detail": (
                    f"Target interface {target_iface!r} not found in ifconfig."
                    if target_iface
                    else "No active wired Ethernet interface detected in ifconfig."
                ),
                "fix_command": None,
            }
        )
    else:
        gbps = float(iface_info.get("link_gbps") or 0.0)
        status = str(iface_info.get("status") or "unknown")
        media = str(iface_info.get("media") or "")
        if status != "active":
            checks.append(
                {
                    "id": "macos_nic_link",
                    "category": "nic",
                    "status": "WARN",
                    "current": f"{iface} ({status})",
                    "recommended": "status: active (e.g. 100GBase-CR4 / 25GBase / 10Gbase)",
                    "detail": f"Interface {iface} link status is {status!r} (check QSFP28/SFP28 DAC seating and switch FEC/autoneg).",
                    "fix_command": f"ifconfig {iface}",
                }
            )
        elif gbps < 10.0:
            checks.append(
                {
                    "id": "macos_nic_link",
                    "category": "nic",
                    "status": "WARN",
                    "current": f"{iface} {gbps:g} GbE ({media})",
                    "recommended": ">= 10 GbE (25GbE / 100GbE recommended)",
                    "detail": f"Interface {iface} negotiated {gbps:g} GbE ({media}).",
                    "fix_command": None,
                }
            )
        else:
            checks.append(
                {
                    "id": "macos_nic_link",
                    "category": "nic",
                    "status": "PASS",
                    "current": f"{iface} {gbps:g} GbE ({media})",
                    "recommended": ">= 10 GbE",
                    "detail": f"Interface {iface} active at {gbps:g} GbE ({media}).",
                    "fix_command": None,
                }
            )

        mtu = int(iface_info.get("mtu") or 0)
        if is_mlx5:
            if mtu == MACOS_MLX5_MAX_MTU:
                checks.append(
                    {
                        "id": "macos_mlx5_mtu",
                        "category": "mtu",
                        "status": "PASS",
                        "current": mtu,
                        "recommended": MACOS_MLX5_MAX_MTU,
                        "detail": (
                            f"{iface} MTU is {mtu} (AppleEthernetMLX5 DriverKit ceiling; "
                            "9000 returns EINVAL; TCP MSS clamping pairs cleanly with Linux MTU 9000)."
                        ),
                        "fix_command": None,
                    }
                )
            elif mtu == 1500:
                fix = f"sudo networksetup -setMTU {iface} {MACOS_MLX5_MAX_MTU}"
                checks.append(
                    {
                        "id": "macos_mlx5_mtu",
                        "category": "mtu",
                        "status": "WARN",
                        "current": mtu,
                        "recommended": MACOS_MLX5_MAX_MTU,
                        "detail": (
                            f"{iface} (AppleEthernetMLX5) MTU is {mtu}; raise to DriverKit max {MACOS_MLX5_MAX_MTU} "
                            "(setting 9000 returns EINVAL on macOS DriverKit)."
                        ),
                        "fix_command": fix,
                    }
                )
                _add_remediation(fix)
            else:
                fix = f"sudo networksetup -setMTU {iface} {MACOS_MLX5_MAX_MTU}"
                checks.append(
                    {
                        "id": "macos_mlx5_mtu",
                        "category": "mtu",
                        "status": "WARN" if mtu < 1500 else "PASS",
                        "current": mtu,
                        "recommended": MACOS_MLX5_MAX_MTU,
                        "detail": f"{iface} (AppleEthernetMLX5) MTU is {mtu} (DriverKit ceiling is {MACOS_MLX5_MAX_MTU}).",
                        "fix_command": fix if mtu < 1500 else None,
                    }
                )
                if mtu < 1500:
                    _add_remediation(fix)
        else:
            checks.append(
                {
                    "id": "macos_nic_mtu",
                    "category": "mtu",
                    "status": "PASS" if mtu >= 1500 else "WARN",
                    "current": mtu,
                    "recommended": ">= 1500",
                    "detail": f"{iface} MTU is {mtu}.",
                    "fix_command": (f"sudo networksetup -setMTU {iface} 1500" if mtu < 1500 else None),
                }
            )
            if mtu < 1500:
                _add_remediation(f"sudo networksetup -setMTU {iface} 1500")

    # 3. macOS TCP + Metal sysctl checks
    for rule in MACOS_SYSCTL_RULES:
        key = rule["key"]
        raw_val = sysctl_values.get(key)
        if raw_val is None:
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "INFO",
                    "current": None,
                    "recommended": rule["recommended"],
                    "detail": f"sysctl `{key}` unavailable on this host.",
                    "fix_command": None,
                }
            )
            continue
        val = int(raw_val)
        ok = (val >= int(rule["target"])) if rule["op"] == ">=" else (val == int(rule["target"]))
        if ok:
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "PASS",
                    "current": val,
                    "recommended": f"{rule['op']} {rule['target']}",
                    "detail": f"{key} = {val} ({rule['label']}).",
                    "fix_command": None,
                }
            )
        else:
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "WARN",
                    "current": val,
                    "recommended": f"{rule['op']} {rule['target']}",
                    "detail": f"{key} = {val} (expected {rule['op']} {rule['target']} for {rule['label']}).",
                    "fix_command": rule["fix"],
                }
            )
            _add_remediation(rule["fix"])

    findings = [c for c in checks if c["status"] in ("WARN", "FAIL")]
    has_fail = any(c["status"] == "FAIL" for c in checks)
    top_status = "FAIL" if has_fail else ("WARN" if findings else "OK")
    return {
        "ok": not has_fail,
        "mode": "fabric_audit",
        "read_only": True,
        "os": "Darwin",
        "iface": iface,
        "interface_info": iface_info,
        "thunderbolt_devices": tb_devices,
        "status": top_status,
        "checks": checks,
        "findings": findings,
        "remediation_commands": remediation,
    }


# =============================================================================
# Pure-Python Linux Parsers
# =============================================================================


def parse_ethtool_coalesce(raw: str) -> dict[str, Any]:
    """Parse `ethtool -c <iface>` output for adaptive coalescing and rx/tx-usecs."""
    out: dict[str, Any] = {
        "adaptive_rx": None,
        "adaptive_tx": None,
        "rx_usecs": None,
        "tx_usecs": None,
    }
    text = raw or ""
    m_adapt = re.search(r"Adaptive RX:\s*(on|off)\s+TX:\s*(on|off)", text, re.IGNORECASE)
    if m_adapt:
        out["adaptive_rx"] = m_adapt.group(1).lower() == "on"
        out["adaptive_tx"] = m_adapt.group(2).lower() == "on"
    m_rx = re.search(r"^\s*rx-usecs:\s*(\d+)", text, re.MULTILINE)
    if m_rx:
        out["rx_usecs"] = int(m_rx.group(1))
    m_tx = re.search(r"^\s*tx-usecs:\s*(\d+)", text, re.MULTILINE)
    if m_tx:
        out["tx_usecs"] = int(m_tx.group(1))
    return out


def parse_ethtool_ring(raw: str) -> dict[str, dict[str, int | None]]:
    """Parse `ethtool -g <iface>` output into `preset_max` and `current` RX/TX ring depths."""
    res: dict[str, dict[str, int | None]] = {
        "preset_max": {"rx": None, "tx": None},
        "current": {"rx": None, "tx": None},
    }
    section: str | None = None
    for line in (raw or "").splitlines():
        s = line.strip()
        sl = s.lower()
        if sl.startswith("pre-set maximums"):
            section = "preset_max"
            continue
        if sl.startswith("current hardware settings"):
            section = "current"
            continue
        if section is None or ":" not in s:
            continue
        k, v = [p.strip() for p in s.split(":", 1)]
        kl = k.lower()
        if kl in ("rx", "tx") and v.isdigit():
            res[section][kl] = int(v)
    return res


def _parse_sysctl_int_tuple(raw: Any) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        try:
            return tuple(int(x) for x in raw)
        except (TypeError, ValueError):
            return None
    parts = str(raw).strip().split()
    if not parts:
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def audit_linux_snapshot(
    iface: str | None,
    sysfs_net: Mapping[str, Any],
    ethtool_c_raw: str | None,
    ethtool_g_raw: str | None,
    sysctl_values: Mapping[str, Any],
) -> dict[str, Any]:
    """Pure-Python Linux fabric audit from `/sys/class/net`, `ethtool -c/-g`, and `sysctl` snapshots."""
    checks: list[dict[str, Any]] = []
    remediation: list[str] = []

    def _add_remediation(cmd: str | None) -> None:
        if cmd and cmd not in remediation:
            remediation.append(cmd)

    # 1. /sys/class/net/<iface> speed & MTU
    speed_mbps = sysfs_net.get("speed_mbps")
    mtu = sysfs_net.get("mtu")
    operstate = str(sysfs_net.get("operstate") or "unknown").lower()
    link_gbps = (float(speed_mbps) / 1000.0) if (isinstance(speed_mbps, (int, float)) and speed_mbps > 0) else 0.0
    iface_disp = iface or "unknown"

    if not iface:
        checks.append(
            {
                "id": "linux_nic_link",
                "category": "nic",
                "status": "WARN",
                "current": "none",
                "recommended": "up >= 10 GbE NIC",
                "detail": "No active non-loopback wired interface detected under /sys/class/net.",
                "fix_command": None,
            }
        )
    else:
        if operstate != "up" or link_gbps <= 0.0:
            checks.append(
                {
                    "id": "linux_nic_link",
                    "category": "nic",
                    "status": "WARN",
                    "current": f"{iface_disp} ({operstate}, speed={speed_mbps})",
                    "recommended": "up >= 10000 Mb/s (25000/100000 Mb/s)",
                    "detail": f"Interface {iface_disp} is {operstate!r} with speed={speed_mbps} Mb/s.",
                    "fix_command": f"ip link show {iface_disp}",
                }
            )
        elif link_gbps < 10.0:
            checks.append(
                {
                    "id": "linux_nic_link",
                    "category": "nic",
                    "status": "WARN",
                    "current": f"{iface_disp} {link_gbps:g} GbE",
                    "recommended": ">= 10 GbE (25GbE / 100GbE recommended)",
                    "detail": f"Interface {iface_disp} negotiated {link_gbps:g} GbE.",
                    "fix_command": None,
                }
            )
        else:
            checks.append(
                {
                    "id": "linux_nic_link",
                    "category": "nic",
                    "status": "PASS",
                    "current": f"{iface_disp} {link_gbps:g} GbE",
                    "recommended": ">= 10 GbE",
                    "detail": f"Interface {iface_disp} is up at {link_gbps:g} GbE.",
                    "fix_command": None,
                }
            )

        mtu_int = int(mtu or 0)
        if mtu_int < 1500:
            fix = f"sudo ip link set dev {iface_disp} mtu 9000"
            checks.append(
                {
                    "id": "linux_nic_mtu",
                    "category": "mtu",
                    "status": "WARN",
                    "current": mtu_int,
                    "recommended": "9000 (shared jumbo switch) or 1500/2034 (dedicated)",
                    "detail": f"{iface_disp} MTU is {mtu_int} (< 1500).",
                    "fix_command": fix,
                }
            )
            _add_remediation(fix)
        else:
            checks.append(
                {
                    "id": "linux_nic_mtu",
                    "category": "mtu",
                    "status": "PASS",
                    "current": mtu_int,
                    "recommended": "9000 (jumbo switch) or 1500/2034 (dedicated)",
                    "detail": (
                        f"{iface_disp} MTU is {mtu_int} "
                        + ("(jumbo frames enabled; pairs cleanly with macOS DriverKit MTU 2034 via TCP MSS clamping)." if mtu_int >= 9000 else "(standard/aligned MTU).")
                    ),
                    "fix_command": None,
                }
            )

    # 2. Interrupt coalescing (`ethtool -c`)
    coalesce = parse_ethtool_coalesce(ethtool_c_raw or "")
    if ethtool_c_raw is None:
        checks.append(
            {
                "id": "linux_ethtool_coalesce",
                "category": "coalescing",
                "status": "INFO",
                "current": "unavailable",
                "recommended": "adaptive-rx off, adaptive-tx off, rx-usecs 0, tx-usecs 0",
                "detail": "ethtool -c output unavailable (install ethtool to audit interrupt coalescing).",
                "fix_command": None,
            }
        )
    else:
        bad_c: list[str] = []
        if coalesce["adaptive_rx"] is True:
            bad_c.append("Adaptive RX=on")
        if coalesce["adaptive_tx"] is True:
            bad_c.append("Adaptive TX=on")
        if coalesce["rx_usecs"] is not None and coalesce["rx_usecs"] > 0:
            bad_c.append(f"rx-usecs={coalesce['rx_usecs']}")
        if coalesce["tx_usecs"] is not None and coalesce["tx_usecs"] > 0:
            bad_c.append(f"tx-usecs={coalesce['tx_usecs']}")
        if bad_c:
            fix = f"sudo ethtool -C {iface_disp} adaptive-rx off adaptive-tx off rx-usecs 0 tx-usecs 0"
            checks.append(
                {
                    "id": "linux_ethtool_coalesce",
                    "category": "coalescing",
                    "status": "WARN",
                    "current": ", ".join(bad_c),
                    "recommended": "adaptive-rx off, adaptive-tx off, rx-usecs 0, tx-usecs 0",
                    "detail": (
                        f"Interrupt coalescing adds tail RTT latency on {iface_disp}: {', '.join(bad_c)}."
                    ),
                    "fix_command": fix,
                }
            )
            _add_remediation(fix)
        else:
            checks.append(
                {
                    "id": "linux_ethtool_coalesce",
                    "category": "coalescing",
                    "status": "PASS",
                    "current": f"adaptive-rx=off, adaptive-tx=off, rx-usecs={coalesce['rx_usecs']}, tx-usecs={coalesce['tx_usecs']}",
                    "recommended": "adaptive off, rx-usecs=0",
                    "detail": f"Low-latency interrupt coalescing configured on {iface_disp}.",
                    "fix_command": None,
                }
            )

    # 3. NIC ring sizes (`ethtool -g`)
    rings = parse_ethtool_ring(ethtool_g_raw or "")
    if ethtool_g_raw is None:
        checks.append(
            {
                "id": "linux_ethtool_rings",
                "category": "rings",
                "status": "INFO",
                "current": "unavailable",
                "recommended": "RX >= 4096, TX >= 4096",
                "detail": "ethtool -g output unavailable (install ethtool to audit ring buffers).",
                "fix_command": None,
            }
        )
    else:
        cur_rx = rings["current"]["rx"]
        cur_tx = rings["current"]["tx"]
        max_rx = rings["preset_max"]["rx"]
        max_tx = rings["preset_max"]["tx"]
        tgt_rx = min(4096, max_rx) if max_rx else 4096
        tgt_tx = min(4096, max_tx) if max_tx else 4096
        low_rx = cur_rx is not None and cur_rx < tgt_rx
        low_tx = cur_tx is not None and cur_tx < tgt_tx
        if low_rx or low_tx:
            fix = f"sudo ethtool -G {iface_disp} rx {tgt_rx} tx {tgt_tx}"
            checks.append(
                {
                    "id": "linux_ethtool_rings",
                    "category": "rings",
                    "status": "WARN",
                    "current": f"RX={cur_rx}, TX={cur_tx}",
                    "recommended": f"RX >= {tgt_rx}, TX >= {tgt_tx}",
                    "detail": f"Ring buffers on {iface_disp} are below target (RX={cur_rx}, TX={cur_tx}; target {tgt_rx}/{tgt_tx}).",
                    "fix_command": fix,
                }
            )
            _add_remediation(fix)
        else:
            checks.append(
                {
                    "id": "linux_ethtool_rings",
                    "category": "rings",
                    "status": "PASS",
                    "current": f"RX={cur_rx}, TX={cur_tx}",
                    "recommended": f"RX >= {tgt_rx}, TX >= {tgt_tx}",
                    "detail": f"NIC ring buffers sized cleanly on {iface_disp} (RX={cur_rx}, TX={cur_tx}).",
                    "fix_command": None,
                }
            )

    # 4. Linux scalar sysctls
    for rule in LINUX_SCALAR_SYSCTL_RULES:
        key = rule["key"]
        raw_val = sysctl_values.get(key)
        if raw_val is None:
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "INFO",
                    "current": None,
                    "recommended": f">= {rule['target']}",
                    "detail": f"sysctl `{key}` unavailable on this host.",
                    "fix_command": None,
                }
            )
            continue
        val = int(raw_val)
        if val >= int(rule["target"]):
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "PASS",
                    "current": val,
                    "recommended": f">= {rule['target']}",
                    "detail": f"{key} = {val} ({rule['label']}).",
                    "fix_command": None,
                }
            )
        else:
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "WARN",
                    "current": val,
                    "recommended": f">= {rule['target']}",
                    "detail": f"{key} = {val} (expected >= {rule['target']} for {rule['label']}).",
                    "fix_command": rule["fix"],
                }
            )
            _add_remediation(rule["fix"])

    # 5. Linux 3-tuple TCP buffer sysctls (`tcp_rmem`, `tcp_wmem`)
    for rule in LINUX_TUPLE_SYSCTL_RULES:
        key = rule["key"]
        tup = _parse_sysctl_int_tuple(sysctl_values.get(key))
        if tup is None or len(tup) < 3:
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "INFO",
                    "current": None,
                    "recommended": f"max >= {rule['min_max']}",
                    "detail": f"sysctl `{key}` unavailable on this host.",
                    "fix_command": None,
                }
            )
            continue
        cur_str = " ".join(str(x) for x in tup)
        if tup[2] >= int(rule["min_max"]):
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "PASS",
                    "current": cur_str,
                    "recommended": f"max >= {rule['min_max']}",
                    "detail": f"{key} = {cur_str} ({rule['label']}).",
                    "fix_command": None,
                }
            )
        else:
            checks.append(
                {
                    "id": rule["id"],
                    "category": rule["category"],
                    "status": "WARN",
                    "current": cur_str,
                    "recommended": f"max >= {rule['min_max']}",
                    "detail": f"{key} max is {tup[2]} (expected >= {rule['min_max']} for {rule['label']}).",
                    "fix_command": rule["fix"],
                }
            )
            _add_remediation(rule["fix"])

    findings = [c for c in checks if c["status"] in ("WARN", "FAIL")]
    has_fail = any(c["status"] == "FAIL" for c in checks)
    top_status = "FAIL" if has_fail else ("WARN" if findings else "OK")
    return {
        "ok": not has_fail,
        "mode": "fabric_audit",
        "read_only": True,
        "os": "Linux",
        "iface": iface,
        "interface_info": {
            "iface": iface,
            "speed_mbps": speed_mbps,
            "link_gbps": link_gbps,
            "mtu": mtu,
            "operstate": operstate,
            "coalesce": coalesce,
            "rings": rings,
        },
        "status": top_status,
        "checks": checks,
        "findings": findings,
        "remediation_commands": remediation,
    }


# =============================================================================
# Live Read-Only Collectors (Zero sudo, Zero mutations, Zero SSH)
# =============================================================================


def _read_sysctl_int(key: str, *, run_fn: Callable[..., Any] = subprocess.run) -> int | None:
    try:
        proc = run_fn(["sysctl", "-n", key], capture_output=True, text=True, timeout=3, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return int(proc.stdout.strip().split()[0])
    except Exception:
        pass
    return None


def _read_linux_sysctl_str(key: str, *, run_fn: Callable[..., Any] = subprocess.run) -> str | None:
    proc_path = Path("/proc/sys") / key.replace(".", "/")
    if proc_path.is_file():
        try:
            return proc_path.read_text(encoding="utf-8").strip()
        except OSError:
            pass
    try:
        proc = run_fn(["sysctl", "-n", key], capture_output=True, text=True, timeout=3, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _select_linux_iface(net_root: Path, target_iface: str | None = None) -> str | None:
    if target_iface:
        return target_iface
    if not net_root.is_dir():
        return None
    best: str | None = None
    best_score: tuple[int, int, int] = (-1, -1, -1)
    for entry in sorted(net_root.iterdir()):
        name = entry.name
        if name == "lo" or name.startswith(("docker", "veth", "br-", "virbr", "tailscale")):
            continue
        if (entry / "wireless").exists():
            continue
        state = ""
        try:
            state = (entry / "operstate").read_text(encoding="utf-8").strip().lower()
        except OSError:
            pass
        speed = -1
        try:
            sp_s = (entry / "speed").read_text(encoding="utf-8").strip()
            speed = int(sp_s)
        except Exception:
            speed = -1
        mtu = 0
        try:
            mtu = int((entry / "mtu").read_text(encoding="utf-8").strip())
        except Exception:
            mtu = 0
        score = (1 if state == "up" else 0, speed, mtu)
        if score > best_score and (state == "up" or speed > 0):
            best_score = score
            best = name
    return best


def run_fabric_audit(
    *,
    iface: str | None = None,
    os_name: str | None = None,
    run_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run read-only local fabric audit on macOS or Linux (zero sudo, zero mutations)."""
    sys_os = os_name or platform.system()
    if sys_os == "Darwin":
        tb_raw = ""
        try:
            p_tb = run_fn(
                ["system_profiler", "SPThunderboltDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if p_tb.returncode == 0 and p_tb.stdout.strip():
                tb_raw = p_tb.stdout
        except Exception:
            pass

        if_raw = ""
        try:
            cmd = ["ifconfig", iface] if iface else ["ifconfig"]
            p_if = run_fn(cmd, capture_output=True, text=True, timeout=5, check=False)
            if p_if.returncode == 0:
                if_raw = p_if.stdout or ""
        except Exception:
            pass

        mlx5_ifaces: set[str] = set()
        try:
            p_io = run_fn(
                ["ioreg", "-r", "-c", "AppleEthernetMLX5", "-d", "4"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if p_io.returncode == 0:
                mlx5_ifaces = detect_macos_mlx5_ifaces(p_io.stdout or "")
        except Exception:
            pass

        sysctls = {rule["key"]: _read_sysctl_int(rule["key"], run_fn=run_fn) for rule in MACOS_SYSCTL_RULES}
        return audit_macos_snapshot(
            tb_raw,
            if_raw,
            sysctls,
            mlx5_ifaces=mlx5_ifaces,
            target_iface=iface,
        )

    if sys_os == "Linux":
        net_root = Path("/sys/class/net")
        chosen = _select_linux_iface(net_root, target_iface=iface)
        sysfs_net: dict[str, Any] = {"speed_mbps": None, "mtu": None, "operstate": "unknown"}
        if chosen:
            ndir = net_root / chosen
            if (ndir / "operstate").is_file():
                try:
                    sysfs_net["operstate"] = (ndir / "operstate").read_text(encoding="utf-8").strip()
                except OSError:
                    pass
            if (ndir / "speed").is_file():
                try:
                    sysfs_net["speed_mbps"] = int((ndir / "speed").read_text(encoding="utf-8").strip())
                except Exception:
                    pass
            if (ndir / "mtu").is_file():
                try:
                    sysfs_net["mtu"] = int((ndir / "mtu").read_text(encoding="utf-8").strip())
                except Exception:
                    pass

        ethtool_c: str | None = None
        ethtool_g: str | None = None
        if chosen:
            try:
                p_c = run_fn(["ethtool", "-c", chosen], capture_output=True, text=True, timeout=5, check=False)
                if p_c.returncode == 0:
                    ethtool_c = p_c.stdout
            except Exception:
                pass
            try:
                p_g = run_fn(["ethtool", "-g", chosen], capture_output=True, text=True, timeout=5, check=False)
                if p_g.returncode == 0:
                    ethtool_g = p_g.stdout
            except Exception:
                pass

        sysctls_l: dict[str, Any] = {}
        for rule in LINUX_SCALAR_SYSCTL_RULES:
            raw_s = _read_linux_sysctl_str(rule["key"], run_fn=run_fn)
            try:
                sysctls_l[rule["key"]] = int(raw_s.split()[0]) if raw_s else None
            except ValueError:
                sysctls_l[rule["key"]] = None
        for rule in LINUX_TUPLE_SYSCTL_RULES:
            sysctls_l[rule["key"]] = _read_linux_sysctl_str(rule["key"], run_fn=run_fn)

        return audit_linux_snapshot(
            chosen,
            sysfs_net,
            ethtool_c,
            ethtool_g,
            sysctls_l,
        )

    return {
        "ok": True,
        "mode": "fabric_audit",
        "read_only": True,
        "os": sys_os,
        "iface": iface,
        "interface_info": {},
        "status": "INFO",
        "checks": [
            {
                "id": "os_support",
                "category": "os",
                "status": "INFO",
                "current": sys_os,
                "recommended": "Darwin or Linux",
                "detail": f"Fabric audit supports macOS (Darwin) and Linux; detected {sys_os}.",
                "fix_command": None,
            }
        ],
        "findings": [],
        "remediation_commands": [],
    }


def format_fabric_audit_human(payload: Mapping[str, Any]) -> str:
    """Format read-only fabric audit output as a concise checklist with copy-paste `sudo` commands."""
    os_name = payload.get("os", "unknown")
    iface = payload.get("iface") or "auto"
    status = payload.get("status", "OK")
    lines = [
        f"HybridAFD Read-Only Fabric Audit ({os_name}, iface={iface}) — {status}",
        "  Mode: read-only (zero sudo, zero OS mutations, zero SSH)",
    ]
    for chk in payload.get("checks") or []:
        st = str(chk.get("status") or "INFO").upper()
        detail = str(chk.get("detail") or chk.get("id") or "")
        lines.append(f"  [{st:4s}] {detail}")
    rems = list(payload.get("remediation_commands") or [])
    if rems:
        lines.append("")
        lines.append("  Copy-paste remediation commands (run manually with explicit review):")
        for cmd in rems:
            lines.append(f"    {cmd}")
    else:
        lines.append("")
        lines.append("  All audited fabric parameters meet high-speed 25GbE–100GbE recommendations.")
    return "\n".join(lines)


__all__ = [
    "MACOS_MLX5_MAX_MTU",
    "audit_linux_snapshot",
    "audit_macos_snapshot",
    "format_fabric_audit_human",
    "parse_ethtool_coalesce",
    "parse_ethtool_ring",
    "parse_macos_ifconfig",
    "parse_macos_thunderbolt_profiler",
    "run_fabric_audit",
]
