#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CI static site builder for HybridAFD GitHub Pages (zero-backend, zero-drift).

Consumes either a staged public export (`--source-dir`) or a release-filtered
view of the repository (`--release <X.Y.Z>`), strictly excluding `lab_only` and
unshipped models/receipts. Invokes the real Python `cli/plan_cmd.py`,
`cli/afd_adapter.py`, and `packages/fabrictune/` solver to emit:

  - `<out>/tokens.css`            Generated directly from `cli/palette.py`
  - `<out>/data/receipts.json`    Release-scoped benchmark receipts + standalone baselines
  - `<out>/data/predictions.json` Losslessly interned plan grid and presets
  - `<out>/data/calibration.json` Predicted vs measured scatter points + band coverage (all 3 tiers)
  - `<out>/assets/cards/...`      Release-scoped pure-SVG summary cards
  - `<out>/assets/receipts/...`   Release-scoped scrubbed hybrid receipt JSON files
  - `<out>/assets/baselines/...`  Release-scoped scrubbed standalone baseline JSON files
  - `<out>/{index.html,styles.css,app.js,.nojekyll}` Copied from `site/`

Pure Python 3.9+ stdlib only. Never imports or executes GPU/Metal binaries.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import statistics
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if _FABRICTUNE_SRC.is_dir() and str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from cli import plan_cmd, plan_evidence, receipt_evidence, schemas  # noqa: E402
from cli.main import build_parser  # noqa: E402
from cli.afd_adapter import (  # noqa: E402
    AfdTopologyAdapter,
    catalog_to_layer_graph,
    compute_wire_bytes_per_token,
    usable_mac_wired_gib,
)
from cli.catalog import (  # noqa: E402
    Catalog, format_layer_mask_ranges, model_backbone_layers, model_moe_layer_indices, parse_layer_mask_spec,
)
from cli.errors import HybridAFDError  # noqa: E402
from cli.palette import TOKENS, TUI_LIGHT_TOKENS  # noqa: E402
from fabrictune.hw_probe import load_link_baselines  # noqa: E402
from fabrictune.solver import compute_inputs_sha256, observe_input_hashes  # noqa: E402
from fabrictune.predictor import SOLVER_PRIORS_VERSION, predict_benchmark  # noqa: E402

MAX_DATA_GZIP_BYTES = 500 * 1024  # 500 KB gzipped JSON budget
_B32_CLEAN_RX = re.compile(r"Copy-Drafter\s*\(B=32\)(?:\s*×32)?")

# Explicit hardware profiles for the precomputed planner grid (exact hardware names only)
GPU_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "rtx_5080_16g",
        "label": "1× RTX 5080 (16 GiB)",
        "short_label": "1× RTX 5080",
        "gpus": 1,
        "vram_gib": 16.0,
        "gpu_arch": "sm_120",
        "gpu_sku": "nvidia_rtx_5080",
        "host_ram_gib": 64.0,
        "standalone": True,
    },
    {
        "id": "rtx_5090_32g",
        "label": "1× RTX 5090 (32 GiB)",
        "short_label": "1× RTX 5090",
        "gpus": 1,
        "vram_gib": 32.0,
        "gpu_arch": "sm_120",
        "gpu_sku": "nvidia_rtx_5090",
        "host_ram_gib": 64.0,
        "standalone": True,
    },
    {
        "id": "2x_rtx_5090_64g",
        "label": "2× RTX 5090 (64 GiB)",
        "short_label": "2× RTX 5090",
        "gpus": 2,
        "vram_gib": 64.0,
        "gpu_arch": "sm_120",
        "gpu_sku": "nvidia_rtx_5090",
        "host_ram_gib": 64.0,
        "standalone": False,
    },
    {
        "id": "rtx_pro_6000_96g",
        "label": "1× RTX PRO 6000 Max-Q (96 GiB)",
        "short_label": "1× RTX PRO 6000",
        "gpus": 1,
        "vram_gib": 96.0,
        "gpu_arch": "sm_120",
        "gpu_sku": "nvidia_rtx_pro_6000_maxq",
        "host_ram_gib": 128.0,
        "standalone": True,
    },
    {
        "id": "2x_rtx_pro_6000_192g",
        "label": "2× RTX PRO 6000 Max-Q (192 GiB)",
        "short_label": "2× RTX PRO 6000",
        "gpus": 2,
        "vram_gib": 192.0,
        "gpu_arch": "sm_120",
        "gpu_sku": "nvidia_rtx_pro_6000_maxq",
        "host_ram_gib": 128.0,
        "standalone": False,
    },
    {
        "id": "1x_dgx_spark_128g",
        "label": "1× DGX Spark GB10 (128 GiB)",
        "short_label": "1× DGX Spark",
        "gpus": 1,
        "vram_gib": 128.0,
        "gpu_arch": "sm_121",
        "gpu_sku": "nvidia_dgx_spark_gb10",
        "host_ram_gib": 128.0,
        "standalone": True,
    },
    {
        "id": "2x_dgx_spark_256g",
        "label": "2× DGX Spark GB10 (256 GiB)",
        "short_label": "2× DGX Spark",
        "gpus": 2,
        "vram_gib": 256.0,
        "gpu_arch": "sm_121",
        "gpu_sku": "nvidia_dgx_spark_gb10",
        "host_ram_gib": 128.0,
        "standalone": False,
    },
)

MAC_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "mac_48g_m4pro",
        "label": "48 GB Apple M4 Pro",
        "short_label": "48 GB M4 Pro",
        "mac_ram_gib": 48.0,
        "mac_sku": "apple_m4_pro_20c",
        "chip_family": "m4_pro",
        "supports_ep2": False,
    },
    {
        "id": "mac_96g_m5ultra",
        "label": "96 GB Mac Studio (M5 Ultra)",
        "short_label": "96 GB M5 Ultra",
        "mac_ram_gib": 96.0,
        "mac_sku": "apple_m5_ultra_80c",
        "chip_family": "m5_ultra",
        "supports_ep2": True,
    },
    {
        "id": "mac_128g_m5max",
        "label": "128 GB Apple M5 Max",
        "short_label": "128 GB M5 Max",
        "mac_ram_gib": 128.0,
        "mac_sku": "apple_m5_max_40c",
        "chip_family": "m5_max",
        "supports_ep2": True,
    },
    {
        "id": "mac_256g_m5ultra",
        "label": "256 GB Mac Studio (M5 Ultra)",
        "short_label": "256 GB M5 Ultra",
        "mac_ram_gib": 256.0,
        "mac_sku": "apple_m5_ultra_80c",
        "chip_family": "m5_ultra",
        "supports_ep2": True,
    },
    {
        "id": "mac_512g_m5ultra",
        "label": "512 GB Mac Studio (M5 Ultra)",
        "short_label": "512 GB M5 Ultra",
        "mac_ram_gib": 512.0,
        "mac_sku": "apple_m5_ultra_80c",
        "chip_family": "m5_ultra",
        "supports_ep2": True,
    },
)

LINK_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "1gbe",
        "label": "1 GbE Ethernet",
        "short_label": "1 GbE",
        "link_class": "1gbe",
        "link_topology": "single_10gbe",
        "ep2_only": False,
    },
    {
        "id": "2.5gbe",
        "label": "2.5 GbE Ethernet",
        "short_label": "2.5 GbE",
        "link_class": "2.5gbe",
        "link_topology": "single_10gbe",
        "ep2_only": False,
    },
    {
        "id": "10gbe",
        "label": "10 GbE Ethernet",
        "short_label": "10 GbE",
        "link_class": "10gbe",
        "link_topology": "single_10gbe",
        "ep2_only": False,
    },
    {
        "id": "dual_10gbe_striped",
        "label": "Dual 10 GbE Striped (EP=2, no TB5)",
        "short_label": "Dual 10 GbE",
        "link_class": "10gbe",
        "link_topology": "dual_10gbe_striped",
        "ep2_only": True,
    },
    {
        "id": "25gbe",
        "label": "25 GbE Ethernet (SFP28)",
        "short_label": "25 GbE",
        "link_class": "25gbe",
        "link_topology": "single_25gbe",
        "ep2_only": False,
    },
    {
        "id": "tb5_pcie_100gbe",
        "label": "25G+ TB5 PCIe NIC (ConnectX-5)",
        "short_label": "25G+ TB5 NIC",
        "link_class": "tb5_pcie_100gbe",
        "link_topology": "single_100gbe",
        "ep2_only": False,
    },
    *(
        {"id": topology, "label": label, "short_label": label, "link_class": kind,
         "link_topology": topology, "ep2_only": True}
        for topology, kind, label in (
            ("dual_25gbe_striped", "25gbe", "Dual 25 GbE striped"),
            ("dual_100gbe_striped", "100gbe", "Dual 100 GbE striped"),
            ("dual_40g_usb4", "40g_usb4", "Dual 40 Gb/s USB4"),
        )
    ),
)


def parse_version(ver: str) -> tuple[int, int, int, int, str]:
    """Parse SemVer string into a comparable tuple where pre-releases sort strictly below finals.

    Example: `0.3.0-rc1` -> `(0, 3, 0, 0, 'rc1')` < `0.3.0` -> `(0, 3, 0, 1, '')`.
    """
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:-([a-zA-Z0-9.-]+))?", ver)
    if not match:
        raise ValueError("Expected an explicit X.Y.Z release")
    major, minor, patch, suffix = match.groups()
    return int(major), int(minor), int(patch), int(suffix is None), suffix or ""


def _file(root: Path, rel: str, *, optional: bool = False) -> Path:
    """Only regular files within the designated tree. Never follow a staged symlink."""
    if not re.fullmatch(r"[\w./-]+", rel) or rel.startswith("/") or ".." in rel.split("/"):
        raise ValueError("Unsafe site path")
    path = root
    for part in Path(rel).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink at {rel}")
    if not (optional and not path.exists()) and not path.is_file():
        raise FileNotFoundError(f"Missing site input {rel}")
    return path


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _check_data(obj: Any, depth: int = 0) -> None:
    """Validate decoded inputs, including expanded evidence and planner extensions."""
    if depth > 64:
        raise ValueError("Data nesting too deep")
    if isinstance(obj, dict):
        if (obj.get("synthetic", False) is not False or obj.get("publishable", True) is not True
                or obj.get("lab_only") or obj.keys() & {"__proto__", "prototype", "constructor"}):
            raise ValueError("Non-public or unsafe data")
        for k, v in obj.items():
            _check_data(k, depth + 1)
            _check_data(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_data(v, depth + 1)
    elif isinstance(obj, str):
        if "SYNTH_" in obj or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]", obj):
            raise ValueError("Unsafe or synthetic data")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("Non-finite number")


def _read_doc(path: Path, *, public: bool = True) -> dict[str, Any]:
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(f"Oversized input: {path.name}")
    # Reject duplicate keys and verify the bounded, losslessly packed receipt format.
    doc = receipt_evidence.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected an object in {path.name}")
    if public:
        _check_data(doc)
    return doc


def _resolve_json_path(doc: Any, path: str) -> Any:
    cur = doc
    for seg in path.split("."):
        m = re.match(r"^([^\[]+)\[(\d+)\]$", seg)
        if m:
            key, idx = m.group(1), int(m.group(2))
            if not isinstance(cur, dict) or key not in cur:
                return None
            arr = cur[key]
            if not isinstance(arr, list) or idx >= len(arr):
                return None
            cur = arr[idx]
        else:
            if not isinstance(cur, dict) or seg not in cur:
                return None
            cur = cur[seg]
    return cur


def _scrub_receipt_narrative(obj: Any, *, parent_key: str = "") -> Any:
    """Scrub internal lab references from narrative strings without touching metrics/hashes."""
    if isinstance(obj, dict):
        return {k: _scrub_receipt_narrative(v, parent_key=k) for k, v in obj.items()
                if k != "text_preview" and not (parent_key == "placement" and k == "layers")}
    if isinstance(obj, list):
        return [_scrub_receipt_narrative(v, parent_key=parent_key) for v in obj]
    if isinstance(obj, str) and parent_key in ("summary", "reason", "evidence", "note"):
        s = obj
        old_name = "hybrid_afd_v2_10gbe.json"
        s = s.replace(f" in {old_name}", "")
        if s.strip() == f"benchmarks/receipts/{old_name}":
            s = "K=20 balanced 16x139,264 KV-capacity budget (K=22 reduces capacity to 4x128K)"
        s = s.replace("parity_cost_m5_ultra_dsv41.json", "Metal 4 MXFP4 microbenchmark")
        s = s.replace("workstation_deepseek_v41_flash_2mac_tb5_rdma.json", "earlier v1 receipt")
        s = s.replace("hybrid_afd_v2_10gbe.json", "K=22 ablation")
        s = re.sub(r"\s*\(6793219\)", "", s)
        s = s.replace("6793219", "")
        return s
    return obj


def _clean_drafter_label(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return "none"
    s = _B32_CLEAN_RX.sub("Exact Decode", s)
    s = re.sub(r"\s*\+\s*Copy-Drafter\b", "", s, flags=re.IGNORECASE).strip()
    return s or "Exact Decode"


def _is_simulated_receipt(rec: Mapping[str, Any]) -> bool:
    return plan_evidence.receipt_origin(rec).startswith("sim")


def _model_rig_slug(rec: Mapping[str, Any]) -> str:
    m = str(((rec.get("topology") or {}).get("model") or {}).get("name") or "model")
    rig = str((rec.get("rig") or {}).get("short_name") or (rec.get("rig") or {}).get("id") or "rig")
    raw = f"{m}-{rig}".lower()
    slug = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    if slug:
        return slug
    fallback = re.sub(r"[^a-z0-9]+", "-", str(rec.get("id") or rec.get("title") or "run").lower()).strip("-")
    return fallback or "run"


def _date_label(ts: Any) -> str:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(ts or ""))
    return m.group(1) if m else ""


def _detect_prompt_set_epoch(rec: Mapping[str, Any]) -> str:
    """The aggregation method alone cannot identify the workload."""
    rows = (rec.get("metrics") or {}).get("concurrency") or []
    if not isinstance(rows, list) or not rows:
        return "unknown"
    limits = {row.get("max_completion_tokens") for row in rows}
    if len(limits) == 1:
        length = limits.pop()
        if type(length) is int and length in (128, 256, 512):
            return f"{length}-tok"
    return "unknown"


def _extract_sim_provenance(rec: Mapping[str, Any]) -> dict[str, Any] | None:
    rig = rec.get("rig") if isinstance(rec.get("rig"), Mapping) else {}
    sim = rig.get("simulated")
    node_sims: list[dict[str, Any]] = []
    topo = rec.get("topology") if isinstance(rec.get("topology"), Mapping) else {}
    for node in topo.get("nodes") or rig.get("nodes") or []:
        if not isinstance(node, Mapping):
            continue
        nsim = node.get("simulated")
        if isinstance(nsim, Mapping) and nsim:
            node_sims.append({
                "node_id": str(node.get("id") or ""),
                "kind": str(node.get("kind") or ""),
                "target": str(nsim.get("target") or ""),
                "host_device": str(nsim.get("host_device") or node.get("device") or ""),
                "cap_gib": nsim.get("cap_gib"),
                "badge": str(nsim.get("badge") or ""),
                "notes": str(nsim.get("notes") or ""),
            })
        elif nsim is True:
            node_sims.append({
                "node_id": str(node.get("id") or ""),
                "kind": str(node.get("kind") or ""),
                "target": str(node.get("label") or ""),
                "host_device": str(node.get("device") or ""),
                "cap_gib": node.get("mem_limit_gib", node.get("cap_gib")),
                "badge": "SIM CAP",
                "notes": "",
            })

    if not _is_simulated_receipt(rec):
        return None

    if isinstance(sim, Mapping) and sim:
        badge = str(sim.get("badge") or "SIM CAP")
        target = str(sim.get("target") or "")
        host_device = str(sim.get("host_device") or "")
        cap_gib = sim.get("cap_gib")
        notes = str(sim.get("notes") or "")
    elif node_sims:
        first = node_sims[0]
        badge = first["badge"] or "SIM CAP"
        target = first["target"]
        host_device = first["host_device"]
        cap_gib = first["cap_gib"]
        notes = first["notes"]
    else:
        badge = "SIM CAP"
        target = ""
        host_device = ""
        cap_gib = None
        notes = ""

    # Deduplicate caveat segments cleanly across rig + node metadata
    caveat_parts: list[str] = []
    seen_low: set[str] = set()

    def _add_part(txt: str) -> None:
        t = txt.strip()
        if not t:
            return
        low = t.lower()
        if low in seen_low or any(low in existing for existing in seen_low):
            return
        seen_low.add(low)
        caveat_parts.append(t)

    _add_part(notes)
    for ns in node_sims:
        if ns["notes"]:
            _add_part(ns["notes"])
        elif ns["target"] and ns["cap_gib"]:
            _add_part(f"{ns['target']} ({ns['cap_gib']} GiB cap on {ns['host_device']})")

    return {
        "badge": badge,
        "target": target,
        "host_device": host_device,
        "cap_gib": cap_gib,
        "caveat": " · ".join(caveat_parts),
        "node_caps": node_sims,
    }


def _positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _trust(rec: Mapping[str, Any]) -> str:
    origin = plan_evidence.receipt_origin(rec)
    if origin == "test_only":
        return "unverified"
    if "trust" in rec:
        return {"sim": "verified_sim", "measured": "verified_native"}.get(origin, "unverified")
    # Older curated records declare simulation on the rig or individual nodes.
    if origin == "sim_unverified":
        return "verified_sim"
    rig = rec.get("rig") or {}
    nodes = (rec.get("topology") or {}).get("nodes") or rig.get("nodes") or []
    if (rig.get("simulated") is False or rec.get("trust_tier") == "verified_native"
            or (nodes and all(n.get("simulated") is False for n in nodes))):
        return "verified_native"
    return "unverified"


def _extract_k_from_receipt(rec: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Extract canonical backbone layer cutoff `(K, K1)` from a hybrid receipt.

    Priority order prevents conflating Nemotron's local MoE count (`placement.local_layers`)
    with its backbone layer cutoff (`placement.spec` = `asym-tp2:35:61` or `prefix:71`):
      1. `placement.spec` (`asym-tp2:<K0>:<K1>`, `prefix:<K>`, `layers:<K>,...`)
      2. `config.local_layers` / `config.rank1_local_layers`
      3. `config.split_label` (`K0=<N>/K1=<M>`, `start_layer=<N>`, `K=<N>`)
      4. `placement.local_layers` / `placement.rank1_local_layers` (last fallback)
    """
    cfg = rec.get("config") if isinstance(rec.get("config"), Mapping) else {}
    topo = rec.get("topology") if isinstance(rec.get("topology"), Mapping) else {}
    pl = topo.get("placement") if isinstance(topo.get("placement"), Mapping) else {}

    spec = str(pl.get("spec") or "").strip()
    if spec:
        m_asym = re.match(r"^asym(?:[-_]tp2)?:(\d+)[:/](\d+)$", spec, re.IGNORECASE)
        if m_asym:
            return int(m_asym.group(1)), int(m_asym.group(2))
        m_pref = re.match(r"^prefix:(\d+)(?::|$)", spec, re.IGNORECASE)
        if m_pref:
            return int(m_pref.group(1)), None
        m_lay = re.match(r"^layers:(\d+),", spec, re.IGNORECASE)
        if m_lay:
            return int(m_lay.group(1)), None

    if cfg.get("local_layers") is not None:
        k0 = int(cfg["local_layers"])
        k1 = int(cfg["rank1_local_layers"]) if cfg.get("rank1_local_layers") is not None else None
        return k0, k1

    slabel = str(cfg.get("split_label") or "")
    if slabel:
        m_k01 = re.search(r"K0=(\d+)\s*/\s*K1=(\d+)", slabel)
        if m_k01:
            return int(m_k01.group(1)), int(m_k01.group(2))
        m_sl = re.search(r"start_layer=(\d+)", slabel)
        if m_sl:
            return int(m_sl.group(1)), None
        m_k = re.search(r"\bK=(\d+)\b", slabel)
        if m_k:
            return int(m_k.group(1)), None

    if pl.get("local_layers") is not None:
        k0 = int(pl["local_layers"])
        k1 = int(pl["rank1_local_layers"]) if pl.get("rank1_local_layers") is not None else None
        return k0, k1

    return None, None


def _infer_receipt_hardware_key(rec: Mapping[str, Any], model_slug: str) -> dict[str, Any]:
    """Preserve recorded hardware and directed links, including physical SIM hosts and actual caps."""
    topo, cfg = rec.get("topology") or {}, rec.get("config") or {}
    model = topo.get("model") or {}
    draft = cfg.get("drafter_name") or (model.get("drafter") or {}).get("name")
    memory = (rec.get("metrics") or {}).get("memory") or {}
    measured = {n["node_id"]: n for n in memory.get("nodes", []) if n.get("node_id")}
    nodes = []
    for node in topo.get("nodes", []):
        if node.get("kind") not in ("cuda", "metal"):
            continue
        n = {k: node[k] for k in ("id", "kind", "role", "label", "device", "memory_type", "gpu_sku",
                                  "gpus", "mem_total_gib", "mem_limit_gib", "shard") if k in node}
        met = measured.get(node.get("id"), {})
        n["used_gib"] = met.get("peak_gib")
        n["mem_limit_gib"] = met.get("limit_gib", n.get("mem_limit_gib"))
        nodes.append(n)
    links = [
        {k: link[k] for k in ("from", "to", "transport", "scope", "link_gbps", "mtu", "rtt_us",
                               "medium", "label", "cables", "effective_gbps") if k in link}
        for link in topo.get("links", [])
    ]
    cuda = [n for n in nodes if n["kind"] == "cuda"]
    macs = [n for n in nodes if n["kind"] == "metal"]
    gpus = cfg.get("tp_size") or (cuda[0].get("gpus") if len(cuda) == 1 else len(cuda) or None)
    gpu_totals = [n.get("mem_total_gib") for n in cuda]
    mac_totals = {n.get("mem_total_gib") for n in macs}
    link = next((lk for lk in links if any(n["id"] == lk.get("from") for n in cuda)), {})
    transport = link.get("transport") or ""
    k, k1 = _extract_k_from_receipt(rec)
    spec = str((topo.get("placement") or {}).get("spec") or "")
    mask = cfg.get("local_layer_mask")
    if spec.startswith("mask:"):
        mask = spec[5:] if mask is None else mask
    if (topo.get("placement") or {}).get("policy") == "mask" and mask is None:
        raise ValueError("Missing explicit placement mask")
    return {
        "model_slug": model_slug, "nodes": nodes, "links": links, "gpus": gpus,
        "gpu_arch": cfg.get("gpu_arch"),
        "gpu_vram_total_gib": sum(gpu_totals) if gpu_totals and all(map(_positive, gpu_totals)) else None,
        "mac_count": len(macs), "mac_ram_gib": next(iter(mac_totals)) if len(mac_totals) == 1 else None,
        "mac_chip": macs[0].get("device") if macs else None,
        "link_class": cfg.get("link_class") or transport.removeprefix("tcp_") or None,
        "link_topology": cfg.get("link_topology"), "link_label": transport or None,
        "local_layers": k, "rank1_local_layers": k1, "local_layer_mask": mask,
        "max_context": cfg.get("max_context") or cfg.get("context_tokens") or cfg.get("context_length"),
        "slots": cfg.get("parallel_slots") or cfg.get("max_slots") or cfg.get("slots"),
        "kv_budget_mode": cfg.get("kv_budget_mode"), "kv_pool_tokens": cfg.get("kv_pool_tokens"),
        "offload_mode": cfg.get("engram_offload") or cfg.get("ple_offload"),
        "wire_req_bytes": model.get("wire_req_bytes"), "wire_resp_bytes": model.get("wire_resp_bytes"),
        "drafter_name": _clean_drafter_label(draft) if draft else None,
        "drafter_enabled": cfg.get("drafter_enabled"), "wire_format": cfg.get("wire_format"),
    }


def _paired_draft_effect(rec: dict, run: dict, concurrency: int) -> dict | None:
    """Expose the same matched control as the planner and monitor."""
    pair = plan_evidence.matched_draft(rec, concurrency, run=run)
    if pair is None:
        return None
    return {"concurrency": concurrency, "control": pair["control"], "drafted_tok_s": pair["drafted_tok_s"],
            "undrafted_tok_s": pair["undrafted_tok_s"], "speedup": pair["speedup_x"]}


def _prefill_rows(metrics: Mapping[str, Any]) -> list[dict]:
    """Report actual token counts even for nominal 8K and 32K receipt windows."""
    windows = list((metrics.get("context") or {}).items())
    windows.extend((None, row) for row in metrics.get("long_context", []))
    return [
        {"window": name, "prompt_tokens": row.get("prompt_tokens"),
         "cold_tok_s": row.get("cold_prefill_tok_s"), "warm_ttft_s": row.get("warm_ttft_s")}
        for name, row in windows if isinstance(row, dict) and _positive(row.get("cold_prefill_tok_s"))
    ]


def _extract_c1_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    c1 = metrics.get("c1") if isinstance(metrics.get("c1"), Mapping) else {}
    active = c1.get("pooled_tok_s")
    if active is None:
        active = c1.get("drafter_on_tok_s")
    base = (
        c1.get("drafter_off_tok_s")
        or c1.get("undrafted_pooled_tok_s")
        or c1.get("base_pooled_tok_s")
        or c1.get("decode_tok_s")
    )
    dflash2 = None
    opt_in = metrics.get("opt_in_drafter")
    if isinstance(opt_in, Mapping):
        df2 = opt_in.get("dflash2") or opt_in
        if isinstance(df2, Mapping):
            df_c1 = df2.get("c1")
            if isinstance(df_c1, Mapping) and isinstance(df_c1.get("pooled_tok_s"), (int, float)):
                dflash2 = round(float(df_c1["pooled_tok_s"]), 1)
    workloads: dict[str, float] = {}
    for k_src, k_dst in (("code_tok_s", "code"), ("math_tok_s", "math"), ("prose_tok_s", "prose"), ("json_tok_s", "json")):
        v = c1.get(k_src)
        if isinstance(v, (int, float)) and float(v) > 0:
            workloads[k_dst] = round(float(v), 1)
    return {
        "active_tok_s": round(float(active), 1) if isinstance(active, (int, float)) else None,
        "base_tok_s": round(float(base), 1) if isinstance(base, (int, float)) else None,
        "dflash2_tok_s": dflash2,
        "workloads": workloads,
    }


def _extract_memory_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Extract GPU/Mac peak memory and true swap telemetry (None if absent, never fabricated)."""
    mem = metrics.get("memory") if isinstance(metrics.get("memory"), Mapping) else {}
    nodes = mem.get("nodes") if isinstance(mem.get("nodes"), list) else []
    cuda_nodes = [n for n in nodes if isinstance(n, Mapping) and n.get("kind") == "cuda"]
    metal_nodes = [n for n in nodes if isinstance(n, Mapping) and n.get("kind") == "metal"]

    def total(field):
        if cuda_nodes and all(_positive(n.get(field)) for n in cuda_nodes):
            return round(sum(n[field] for n in cuda_nodes), 2)
        return None

    gpu_peak = total("peak_gib")
    gpu_limit = total("limit_gib")
    per_gpu = cuda_nodes[0].get("per_gpu_peak_gib") if cuda_nodes and isinstance(cuda_nodes[0].get("per_gpu_peak_gib"), list) else None

    mac_peak = metal_nodes[0].get("peak_gib") if metal_nodes else None
    mac_limit = metal_nodes[0].get("limit_gib") if metal_nodes else None

    # Fallback to top-level standalone memory fields when `nodes` is empty
    if gpu_peak is None and isinstance(mem.get("gpu_vram_peak_gib"), (int, float)):
        gpu_peak = round(float(mem["gpu_vram_peak_gib"]), 2)
    if mac_peak is None:
        for mk in ("mac_wired_peak_gib", "mac_phys_footprint_peak_gb", "mac_total_approx_gib"):
            if isinstance(mem.get(mk), (int, float)):
                mac_peak = round(float(mem[mk]), 2)
                break
    if mac_limit is None and isinstance(mem.get("cap_gib"), (int, float)):
        mac_limit = round(float(mem["cap_gib"]), 2)

    # A zero growth delta does not establish zero system swap in use.
    swap_mb = next((mem[k] for k in ("swap_delta_mb", "swap_growth_mb", "mac_swap_growth_mb")
                    if type(mem.get(k)) in (int, float)), None)
    swap_used = next((mem[k] for k in ("system_swap_used_mb", "mac_swap_used_mb", "swap_used_mb")
                      if type(mem.get(k)) in (int, float)), None)

    # Read actual sentinel telemetry (None if absent, never fabricated)
    overflows: int | None = None
    ovf_raw = mem.get("reserve_overflows")
    if isinstance(ovf_raw, (int, float)) and not isinstance(ovf_raw, bool):
        overflows = int(ovf_raw)
    growth_bytes: int | None = None
    grw_raw = mem.get("max_mid_pass_growth_bytes")
    if isinstance(grw_raw, (int, float)) and not isinstance(grw_raw, bool):
        growth_bytes = int(grw_raw)

    return {
        "gpu_peak_gib": gpu_peak,
        "gpu_limit_gib": gpu_limit,
        "per_gpu_peak_gib": [round(float(x), 2) for x in per_gpu] if per_gpu else None,
        "mac_peak_gib": mac_peak,
        "mac_limit_gib": mac_limit,
        "swap_delta_mb": swap_mb,
        "swap_used_mb": swap_used,
        "reserve_overflows": overflows,
        "max_mid_pass_growth_bytes": growth_bytes,
    }


def _extract_concurrency(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in metrics.get("concurrency") or []:
        if not isinstance(row, Mapping):
            continue
        c = row.get("concurrency")
        agg = row.get("agg_tok_s")
        per_u = row.get("per_user_tok_s")
        if type(c) is int and c > 1 and _positive(agg):
            rows.append({
                "c": c, "agg_method": row.get("agg_method"),
                "agg_tok_s": round(float(agg), 2),
                "per_user_tok_s": round(float(per_u), 2) if isinstance(per_u, (int, float)) else None,
            })
    return rows


def generate_tokens_css() -> str:
    """Emit `tokens.css` directly from `cli/palette.py` so static site colors never drift."""
    dark = TOKENS
    light = TUI_LIGHT_TOKENS

    lines = [
        "/* SPDX-License-Identifier: Apache-2.0 */",
        "/* Auto-generated from cli/palette.py by tools/build_pages_site.py — do not hand-edit. */",
        ":root {",
        "  color-scheme: dark;",
        f"  --plane: {dark['PLANE'].css};",
        "  --chassis: #0D0E11;",
        f"  --panel: {dark['PANEL'].css};",
        f"  --raised: {dark['RAISED'].css};",
        f"  --screen: {dark['SCREEN'].css};",
        f"  --line: {dark['LINE'].css};",
        f"  --line-2: {dark['LINE2'].css};",
        f"  --grid: {dark['GRID'].css};",
        f"  --ink-1: {dark['INK1'].css};",
        f"  --ink-2: {dark['INK2'].css};",
        f"  --ink-3: {dark['INK3'].css};",
        f"  --ink-4: {dark['INK4'].css};",
        f"  --mag-1: {dark['MAG_1'].css};",
        f"  --mag-2: {dark['MAG_2'].css};",
        f"  --mag-3: {dark['MAG_3'].css};",
        f"  --mag-4: {dark['MAG_4'].css};",
        f"  --mag-5: {dark['MAG_5'].css};",
        f"  --cyan: {dark['CYAN'].css};",
        f"  --cyan-fill: {dark['CYAN_FILL'].css};",
        f"  --green: {dark['GREEN'].css};",
        f"  --green-t: {dark['GREEN_T'].css};",
        f"  --violet: {dark['VIOLET'].css};",
        f"  --violet-t: {dark['VIOLET_T'].css};",
        f"  --violet-2: {dark['VIOLET_2'].css};",
        f"  --violet-2-t: {dark['VIOLET_2_T'].css};",
        f"  --wire-t: {dark['WIRE_T'].css};",
        f"  --warn: {dark['WARN'].css};",
        f"  --fault: {dark['FAULT'].css};",
        "  /* Semantic & Fabric SVG aliases */",
        "  --bezel: rgba(255, 255, 255, 0.05);",
        f"  --grat: {dark['GRID'].css};",
        "  --grat-2: rgba(255, 255, 255, 0.105);",
        "  --rtx: var(--green);",
        "  --rtx-t: var(--green-t);",
        "  --wire: #B0591C;",
        "  --mac: var(--violet);",
        "  --mac-t: var(--violet-t);",
        "  --mac-2: var(--violet-2);",
        "  --tok: var(--mag-3);",
        "  --tok-t: var(--mag-4);",
        "  --pkt: #FF4D5A;",
        "  --ref: #D5DADE;",
        "  --caution: var(--warn);",
        "  --node-0: var(--green);",
        "  --node-1: var(--violet);",
        "  --node-2: var(--cyan-fill);",
        "  --node-3: #D9902B;",
        "  --node-4: var(--mag-3);",
        "  --node-0-t: var(--green-t);",
        "  --node-1-t: var(--violet-t);",
        "  --node-2-t: var(--cyan);",
        "  --node-3-t: var(--warn);",
        "  --node-4-t: var(--mag-4);",
        "  --ser-0: var(--mag-4);",
        "  --ser-1: var(--cyan);",
        "  --ser-2: var(--green-t);",
        "  --ser-3: var(--violet-t);",
        "  --ser-4: var(--warn);",
        "  --ser-5: var(--wire-t);",
        "  --on-fill: #0A0B0C;",
        '  --f-fig: "DIN Alternate", "Bahnschrift", "Roboto Condensed", "Arial Narrow", system-ui, sans-serif;',
        '  --f-lab: "DIN Condensed", "DIN Alternate", "Bahnschrift", "Arial Narrow", system-ui, sans-serif;',
        '  --f-ui: system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;',
        '  --f-mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace;',
        "  --gap: 14px;",
        "  --pad: 16px;",
        "  --r: 3px;",
        "}",
        "",
        ':root[data-theme="light"] {',
        "  color-scheme: light;",
        "  --plane: #F3F1EA;",
        "  --chassis: #ECE9E1;",
        "  --panel: #FCFBF7;",
        "  --raised: #F1EEE6;",
        "  --screen: #FFFFFF;",
        "  --line: rgba(17, 22, 29, 0.13);",
        "  --line-2: rgba(17, 22, 29, 0.28);",
        "  --bezel: rgba(17, 22, 29, 0.04);",
        "  --grid: rgba(17, 22, 29, 0.06);",
        "  --grat: rgba(17, 22, 29, 0.06);",
        "  --grat-2: rgba(17, 22, 29, 0.14);",
        f"  --ink-1: {light['INK1'].css};",
        f"  --ink-2: {light['INK2'].css};",
        f"  --ink-3: {light['INK3'].css};",
        f"  --ink-4: {light['INK4'].css};",
        f"  --mag-1: {light['MAG_1'].css};",
        f"  --mag-2: {light['MAG_2'].css};",
        f"  --mag-3: {light['MAG_3'].css};",
        f"  --mag-4: {light['MAG_4'].css};",
        f"  --mag-5: {light['MAG_5'].css};",
        f"  --cyan: {light['CYAN'].css};",
        f"  --cyan-fill: {light['CYAN_FILL'].css};",
        f"  --green: {light['GREEN'].css};",
        f"  --green-t: {light['GREEN_T'].css};",
        f"  --violet: {light['VIOLET'].css};",
        f"  --violet-t: {light['VIOLET_T'].css};",
        f"  --violet-2: {light['VIOLET_2'].css};",
        f"  --violet-2-t: {light['VIOLET_2_T'].css};",
        "  --wire: #944616;",
        f"  --wire-t: {light['WIRE_T'].css};",
        f"  --warn: {light['WARN'].css};",
        f"  --fault: {light['FAULT'].css};",
        "  --pkt: #D92B3A;",
        "  --ref: #4A5058;",
        "  --node-0: var(--green);",
        "  --node-1: var(--violet);",
        "  --node-2: var(--cyan-fill);",
        "  --node-3: #9A6700;",
        "  --node-4: var(--mag-3);",
        "  --node-0-t: var(--green-t);",
        "  --node-1-t: var(--violet-t);",
        "  --node-2-t: var(--cyan);",
        "  --node-3-t: #9A6700;",
        "  --node-4-t: var(--mag-4);",
        "  --on-fill: #FFFFFF;",
        "}",
        "",
    ]
    return "\n".join(lines)


def _filter_catalog_for_release(source_dir: Path, release: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and strictly release-filter `models/catalog.json` (zero `lab_only` or future models)."""
    cat_path = _file(source_dir, "models/catalog.json")
    raw_cat = _read_doc(cat_path, public=False)
    target_v = parse_version(release)
    active_models: list[dict[str, Any]] = []
    for m in raw_cat.get("models") or []:
        if not isinstance(m, dict):
            raise ValueError("Invalid model identity")
        if bool(m.get("lab_only", False)):
            continue
        m_rel = m.get("public_release")
        if not m_rel:
            continue
        model_v = parse_version(str(m_rel))
        if model_v[3] and model_v <= target_v:
            if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", m["slug"]):
                raise ValueError("Invalid public model slug")
            if not re.fullmatch(r"[A-Za-z0-9._-]+", m["quant_family"]):
                raise ValueError("Invalid quant family")
            _check_data(m)
            if any(other["slug"] == m["slug"] for other in active_models):
                raise ValueError("Duplicate public model slug")
            active_models.append(dict(m))
    if not active_models:
        raise ValueError(f"No public models matched release {release!r} in {cat_path}")

    filtered_cat = dict(raw_cat)
    filtered_cat["models"] = active_models
    filtered_cat.pop("lab_anchor_receipts", None)
    rel_block = dict(filtered_cat.get("release") or {})
    rel_block["version"] = release
    filtered_cat["release"] = rel_block
    return filtered_cat, active_models


def _sanitize_and_write_svg_text(raw_svg: str, out_dir: Path, rel: str) -> str:
    if len(raw_svg.encode("utf-8")) > 2_000_000:
        raise ValueError("Oversized card")
    svg = _B32_CLEAN_RX.sub("Exact Decode", raw_svg)
    if "<!" in svg or "<?" in svg:
        raise ValueError("Unexpected SVG declaration")
    root = ET.fromstring(svg)
    allowed = {"svg", "defs", "title", "desc", "style", "g", "use", "rect", "line", "polyline",
               "polygon", "path", "circle", "ellipse", "text", "tspan", "linearGradient",
               "radialGradient", "stop", "clipPath", "pattern", "mask"}
    for node in root.iter():
        tag = node.tag.removeprefix("{http://www.w3.org/2000/svg}")
        if tag not in allowed or (node is root and tag != "svg") or (tag == "style" and len(node)):
            raise ValueError(f"Unexpected SVG element: {node.tag}")
        for key, value in node.attrib.items():
            name = key.split("}")[-1].lower()
            if (name.startswith("on") or name in ("base", "src")
                    or (name == "href" and not re.fullmatch(r"#[\w.-]+", value))):
                raise ValueError("Unsafe SVG attribute")
        # Check decoded values as character references can disguise CSS functions.
        for value in [*node.attrib.values(), node.text if tag == "style" else ""]:
            css = re.sub(r"url\(#[\w.-]+\)", "", value or "")
            if re.search(r"@import|\\|/\*|(?:url|image(?:-set)?|src)\s*\(", css, re.I):
                raise ValueError("Unsafe SVG style")
    dst = out_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(svg, encoding="utf-8")
    return rel


def _sanitize_and_copy_svg(path: Path, out_dir: Path, rel: str) -> str:
    if path.stat().st_size > 2_000_000:
        raise ValueError("Oversized card")
    return _sanitize_and_write_svg_text(path.read_text(encoding="utf-8"), out_dir, rel)


def _render_standalone_card_assets(
    out_dir: Path, doc: dict[str, Any], catalog_model: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Deterministically render 1200x675 summary + optional fidelity SVG cards for standalone baselines."""
    from dashboard import card_svg as card_svg_mod  # noqa: PLC0415

    slug = re.sub(r"[^a-z0-9]+", "-", str(doc.get("id") or "").lower()).strip("-")
    if not slug or not re.fullmatch(r"[a-z0-9-]+", slug):
        return None, None
    card_raw = card_svg_mod.render_standalone_card_svg(doc, catalog_model)
    card_rel = _sanitize_and_write_svg_text(card_raw, out_dir, f"assets/cards/{slug}/card.svg")
    fid_raw = card_svg_mod.render_standalone_fidelity_svg(doc, catalog_model)
    fid_rel = (
        _sanitize_and_write_svg_text(fid_raw, out_dir, f"assets/cards/{slug}/fidelity.svg")
        if fid_raw else None
    )
    return card_rel, fid_rel


def _resolve_card_assets(
    source_dir: Path, out_dir: Path, rec: dict[str, Any], receipt_path: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve local release summary + fidelity SVGs without altering hardware or SIM status."""
    slug = _model_rig_slug(rec)
    path = _file(source_dir, f"docs/assets/cards/{slug}/card.svg", optional=True)
    if not path.exists():
        # A shared capacity card may have a different rig slug. Accept only
        # a unique SVG paired with this exact JSON in the public matrix.
        matrix = _file(source_dir, "docs/HARDWARE_MATRIX.md", optional=True)
        if not receipt_path or not matrix.exists():
            return None, None
        if matrix.stat().st_size > 2_000_000:
            raise ValueError("Oversized hardware matrix")
        matches = {m for line in matrix.read_text(encoding="utf-8").splitlines()
                   if f"[JSON](../{receipt_path})" in line and line.count("[JSON]") == 1
                   for m in re.findall(r"\[SVG\]\(assets/cards/([a-z0-9-]+)/card\.svg\)", line)}
        if not matches:
            return None, None
        model = re.sub(r"[^a-z0-9]+", "-", rec["topology"]["model"]["name"].lower()).strip("-")
        if len(matches) != 1 or not next(iter(matches)).startswith(model + "-"):
            raise ValueError("Ambiguous or mismatched matrix card")
        slug, = matches
        path = _file(source_dir, f"docs/assets/cards/{slug}/card.svg")
    card_rel = _sanitize_and_copy_svg(path, out_dir, f"assets/cards/{slug}/card.svg")
    fid_path = _file(source_dir, f"docs/assets/cards/{slug}/fidelity.svg", optional=True)
    fid_rel = (
        _sanitize_and_copy_svg(fid_path, out_dir, f"assets/cards/{slug}/fidelity.svg")
        if fid_path.exists() else None
    )
    return card_rel, fid_rel


def _resolve_card_svg(
    source_dir: Path, out_dir: Path, rec: dict[str, Any], receipt_path: str | None = None,
) -> str | None:
    """Resolve a local release card without changing the receipt's hardware or SIM status."""
    card_rel, _ = _resolve_card_assets(source_dir, out_dir, rec, receipt_path)
    return card_rel


def _resolve_model_fidelity_svg(
    source_dir: Path, out_dir: Path, model: Mapping[str, Any],
) -> str | None:
    slug = str(model.get("slug") or "")
    stem = re.sub(r"-(?:bf16|fp8|nvfp4|mxfp4|q8|q4)$", "", slug)
    if not stem or not re.fullmatch(r"[a-z0-9-]+", stem):
        return None
    path = _file(source_dir, f"docs/assets/models/{stem}-fidelity.svg", optional=True)
    if not path.exists():
        return None
    return _sanitize_and_copy_svg(path, out_dir, f"assets/models/{stem}-fidelity.svg")


def _build_model_architecture(m: dict, records: Sequence[dict] = ()) -> dict[str, Any]:
    """Keep projected wire sizes separate from recorded per-row bytes."""
    slug = m["slug"]
    arch = m.get("architecture") or {}
    raw_layers = model_backbone_layers(m)
    engram_gib = round(float(m.get("engram_gib") or 0.0), 1)
    graph = catalog_to_layer_graph(m)
    dense_layers = int(arch.get("dense_layers") or 0)
    moe_list = model_moe_layer_indices(m)
    wire = {}
    for link in LINK_PROFILES:
        sizes = compute_wire_bytes_per_token(graph, 1, link_topology=link["link_topology"],
                                             wire_format=graph["default_wire_format"])
        wire[str(int(sizes["wire_bytes_per_layer_per_token"]))] = [
            sizes["tx_bytes_per_layer_per_token"], sizes["rx_bytes_per_layer_per_token"]]

    # Catalog counts are not always zero-based layer IDs. Use the public
    # topology annotations only when the released records agree.
    def common(values):
        return values[0] if values and all(v == values[0] for v in values) else None

    drafter_raw = m.get("drafter") if isinstance(m.get("drafter"), Mapping) else (
        m.get("bundled_drafter") if isinstance(m.get("bundled_drafter"), Mapping) else None
    )
    drafter_out: dict[str, Any] | None = None
    if drafter_raw:
        dname = str(drafter_raw.get("name") or "Drafter")
        dname = _B32_CLEAN_RX.sub("Exact", dname).strip()
        short_d = "DSpark" if "dspark" in dname.lower() else (
            "Native MTP" if "native mtp" in dname.lower() else dname
        )
        dblock = int(drafter_raw.get("block") or drafter_raw.get("depth") or 1)
        drafter_out = {
            "name": short_d,
            "block": dblock,
            "tap_layers": drafter_raw.get("tap_layers") or [],
        }

    features: dict[str, Any] = {}
    if engram_gib > 0.0:
        ids = common([(r.get("features") or {}).get("engram_layers") for r in records])
        if ids and all(type(i) is int and 0 <= i < raw_layers for i in ids):
            features["engram_layers"] = ids
        features["engram_gib"] = {"total": engram_gib}
    if dense_layers > 0:
        features["dense_layers"] = dense_layers

    short_name = str(m.get("name") or slug).split(" (", 1)[0]
    if short_name.endswith("-1017"):
        short_name = short_name[: -len("-1017")]

    out: dict[str, Any] = {
        "short_name": short_name,
        "layers": raw_layers,
        "hidden": graph.get("hidden_size"),
        "experts": graph.get("num_experts"),
        "topk": graph.get("num_experts_per_tok"),
        "wire_by_total": wire,
        "params_total_b": common([r.get("params_total_b") for r in records]),
        "params_active_b": common([r.get("params_active_b") for r in records]),
        "drafter": drafter_out,
        "features": features,
    }
    if moe_list is not None:
        out["moe_layer_indices"] = moe_list
    return out


def _canonical_native_pin_sha256(doc: Mapping[str, Any]) -> str:
    """Export-invariant canonical SHA-256 of an unpacked receipt (drops only topology.placement.layers)."""
    canon = json.loads(json.dumps(doc))
    if isinstance(canon.get("topology"), dict) and isinstance(canon["topology"].get("placement"), dict):
        canon["topology"]["placement"].pop("layers", None)
    return hashlib.sha256(
        json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _eligible_for_native_pin(rec: Mapping[str, Any]) -> bool:
    """True only for uncapped receipts that lack top-level trust and carry zero sim/synthetic/test_only markers."""
    if plan_evidence.receipt_origin(rec) != "unverified":
        return False
    if "trust" in rec:
        return False
    if rec.get("test_only") or rec.get("synthetic") or rec.get("simulated"):
        return False
    rig = rec.get("rig") if isinstance(rec.get("rig"), Mapping) else {}
    topo = rec.get("topology") if isinstance(rec.get("topology"), Mapping) else {}
    topo_rig = topo.get("rig") if isinstance(topo.get("rig"), Mapping) else {}
    for obj in (rig, topo_rig):
        if obj.get("simulated") or obj.get("test_only") or obj.get("synthetic"):
            return False
    nodes = list(topo.get("nodes") or []) + list(rig.get("nodes") or [])
    if any(isinstance(n, Mapping) and (n.get("simulated") or n.get("test_only") or n.get("synthetic")) for n in nodes):
        return False
    return True


def _load_native_pins(source_dir: Path) -> dict[str, str]:
    """Load optional SHA-256 pins for uncapped native hybrid receipts lacking top-level trust."""
    pin_path = _file(source_dir, "benchmarks/native_pins.json", optional=True)
    if not pin_path.is_file():
        return {}
    doc = _read_doc(pin_path)
    if doc.get("schema") != "hybridafd.native_pins.v1":
        raise ValueError("Unsupported native_pins schema")
    pins_raw = doc.get("pins")
    if not isinstance(pins_raw, list):
        raise ValueError("Invalid native_pins list")
    out: dict[str, str] = {}
    for item in pins_raw:
        if not isinstance(item, Mapping):
            raise ValueError("Invalid native_pins entry")
        rel = item.get("receipt_path")
        sha = item.get("sha256")
        if (not isinstance(rel, str) or not re.fullmatch(r"benchmarks/receipts/[\w.-]+\.json", rel)
                or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha)
                or rel in out):
            raise ValueError(f"Invalid native_pins record: {rel!r}")
        out[rel] = sha
    return out


def _weights_label(model: Mapping[str, Any], doc: Mapping[str, Any]) -> str:
    """Derive exact weights label (e.g. 'BF16+FP8 K=8') from receipt config/provenance."""
    cfg = doc.get("config") if isinstance(doc.get("config"), Mapping) else {}
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), Mapping) else {}
    remote_q = cfg.get("remote_quant") or cfg.get("remote_quant_family") or prov.get("remote_quant_family")
    if remote_q:
        base_q = str(prov.get("quant_family") or model.get("quant_family") or model.get("quant") or "").upper()
        rem_q = str(remote_q).upper()
        k = cfg.get("local_layers")
        if k is None and isinstance(cfg.get("local_layer_mask"), str):
            try:
                k = len(parse_layer_mask_spec(cfg["local_layer_mask"], model_backbone_layers(model)))
            except ValueError:
                k = None
        if k is None:
            runner = str((doc.get("engine") or {}).get("runner") or "")
            m_mask = re.search(r"--local-layer-mask\s+([0-9a-fA-Fx,:-]+)", runner)
            if m_mask:
                try:
                    k = len(parse_layer_mask_spec(m_mask.group(1), model_backbone_layers(model)))
                except ValueError:
                    k = None
        return f"{base_q}+{rem_q} K={int(k)}" if k is not None else f"{base_q}+{rem_q}"
    return str(model.get("quant") or model.get("quant_family") or "")


_FIDELITY_SUITE_ORDER: tuple[tuple[str, str], ...] = (
    ("ifeval", "IFEval"),
    ("gsm8k", "GSM8K"),
    ("humaneval_plus", "HumanEval+"),
    ("mbpp_plus", "MBPP+"),
)


def _extract_fidelity(metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract normalized Stage 1 KL and Stage 2 benchmark fidelity when recorded."""
    fid = metrics.get("fidelity")
    if not isinstance(fid, Mapping):
        return None
    out: dict[str, Any] = {}
    kl = fid.get("kl")
    if isinstance(kl, Mapping):
        out["kl"] = {
            k: kl.get(k) for k in (
                "mean_kl", "top1_agreement_pct", "comparison_kl", "comparison_label",
                "delta_pct", "vocab_size", "tokens_evaluated", "reference_label",
                "method", "is_reference",
            ) if kl.get(k) is not None
        }
    s2 = fid.get("stage2")
    if isinstance(s2, Mapping):
        bms_raw = s2.get("benchmarks") if isinstance(s2.get("benchmarks"), Mapping) else {}
        ordered_bms: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for key, label in _FIDELITY_SUITE_ORDER:
            row = bms_raw.get(key)
            if isinstance(row, Mapping):
                seen_keys.add(key)
                ordered_bms.append({
                    "id": key, "label": label,
                    **{k: row.get(k) for k in (
                        "pct", "ref_pct", "passed", "n", "delta_vs_ref_pp",
                        "ci95_half_pp", "mcnemar_p", "holm_p",
                    ) if row.get(k) is not None},
                })
        for key in sorted(bms_raw):
            if key in seen_keys or not isinstance(bms_raw[key], Mapping):
                continue
            row = bms_raw[key]
            ordered_bms.append({
                "id": key, "label": key.replace("_", " ").upper(),
                **{k: row.get(k) for k in (
                    "pct", "ref_pct", "passed", "n", "delta_vs_ref_pp",
                    "ci95_half_pp", "mcnemar_p", "holm_p",
                ) if row.get(k) is not None},
            })
        out["stage2"] = {
            **{k: s2.get(k) for k in (
                "suite", "thinking_mode", "reference_label", "is_reference", "min_holm_p", "verdict",
            ) if s2.get(k) is not None},
            "benchmarks": ordered_bms,
        }
    return out or None


_GPU_FACET_ORDER: tuple[tuple[str, str], ...] = (
    ("1x_5090", "1× RTX 5090"),
    ("2x_5090", "2× RTX 5090"),
    ("1x_6000", "1× RTX PRO 6000"),
    ("2x_6000", "2× RTX PRO 6000"),
    ("mac_only", "Mac only"),
)

_MAC_FACET_ORDER: tuple[tuple[str, str], ...] = (
    ("48g", "48G"),
    ("96g", "96G"),
    ("128g", "128G"),
    ("256g", "256G"),
    ("512g", "512G"),
    ("gpu_only", "GPU only"),
)


def _run_facets(mode: str, hw: Mapping[str, Any]) -> dict[str, str]:
    """Classify a measured run into deterministic GPU and Mac filter facets."""
    if mode == "standalone_mac":
        gpu_id = "mac_only"
    else:
        gpus = int(hw.get("gpus") or 1)
        vram = float(hw.get("gpu_vram_total_gib") or 0.0)
        if gpus == 2:
            gpu_id = "2x_5090" if vram <= 80.0 else "2x_6000"
        else:
            gpu_id = "1x_5090" if vram <= 40.0 else "1x_6000"

    if mode == "standalone_gpu":
        mac_id = "gpu_only"
    else:
        ram = int(round(float(hw.get("mac_ram_gib") or 0.0)))
        mac_id = f"{ram}g" if ram in (48, 96, 128, 256, 512) else "512g"
    return {"gpu": gpu_id, "mac": mac_id}


def _short_rig_label(mode: str, hw: Mapping[str, Any], title: str) -> str:
    """Concise rig label for aligned index table rows."""
    if mode == "standalone_gpu":
        vram = hw.get("gpu_vram_total_gib")
        dev = str(hw.get("device") or title)
        if "6000" in dev:
            return f"RTX PRO 6000 {int(round(float(vram)))}G" if vram else "RTX PRO 6000"
        return dev.split(" (", 1)[0]
    if mode == "standalone_mac":
        ram = hw.get("mac_ram_gib")
        dev = str(hw.get("device") or title)
        chip = "M5 Ultra" if "m5 ultra" in dev.lower() else (
            "M5 Max" if "m5 max" in dev.lower() else (
                "M4 Pro" if "m4 pro" in dev.lower() else dev.split(" (", 1)[0]
            )
        )
        return f"{int(round(float(ram)))}G {chip}" if ram else chip
    return title


def _extract_preset_reproduce(
    source_dir: Path,
    filtered_cat: Catalog,
    allowed_receipt_relpaths: set[str],
) -> dict[str, dict[str, Any]]:
    """Collect CLI reproduce commands from presets without copying any projected metrics."""
    parser = build_parser()
    tuning = source_dir / "tuning"
    if tuning.is_symlink() or any(p.is_symlink() for p in tuning.glob("*.json")):
        raise ValueError("Unsafe tuning source")
    original_root = plan_cmd.REPO_ROOT
    original_evidence_root = plan_evidence.REPO_ROOT
    out: dict[str, dict[str, Any]] = {}
    try:
        plan_cmd.REPO_ROOT = plan_evidence.REPO_ROOT = source_dir
        presets = _plan(parser, filtered_cat, ["--list-presets"])["payload"].get("presets") or []
        for preset in presets:
            rel = preset.get("receipt")
            name = preset.get("name")
            if rel not in allowed_receipt_relpaths or not isinstance(name, str):
                continue
            cell = _plan(parser, filtered_cat, ["--preset", name])
            payload = cell["payload"]
            result = payload if payload.get("ok") else payload.get("details", {})
            row = result.get("selected") or result.get("plan")
            raw_cmds = row.get("commands") if isinstance(row, Mapping) else None
            commands = {
                str(k): str(v) for k, v in (raw_cmds or {}).items()
                if isinstance(k, str) and isinstance(v, str)
            }
            out[rel] = {
                "preset": name,
                "plan_cmd": f"./hybridafd plan --preset {name}",
                "commands": commands,
            }
    finally:
        plan_cmd.REPO_ROOT = original_root
        plan_evidence.REPO_ROOT = original_evidence_root
    return out


def _build_receipts_payload(
    source_dir: Path,
    out_dir: Path,
    active_models: Sequence[dict[str, Any]],
    *,
    release: str,
    filtered_cat: Catalog | None = None,
) -> tuple[dict[str, Any], set[str]]:
    """Build release-scoped `receipts.json` and copy cards + scrubbed JSON receipts."""
    models_by_slug = {str(m["slug"]): m for m in active_models}
    allowed_receipt_relpaths: set[str] = set()
    hybrid_items: list[dict[str, Any]] = []
    baseline_items: list[dict[str, Any]] = []
    ids: set[str] = set()
    recorded_models: dict[str, list] = {}
    masks_by_slug: dict[str, dict[str, list[int]]] = {}
    native_pins = _load_native_pins(source_dir)

    def record(model, doc, rel, mode, hardware, *, raw_sha256: str | None = None):
        hybrid = mode == "hybrid"
        expected = schemas.BENCHMARK_SCHEMA if hybrid else schemas.STANDALONE_BASELINE_SCHEMA
        if doc.get("schema") != expected or not re.fullmatch(r"[\w.+-]+", doc["id"]) or doc["id"] in ids:
            raise ValueError(f"Invalid or duplicate receipt: {rel}")
        ids.add(doc["id"])
        _check_data(doc)
        rec = _scrub_receipt_narrative(doc)
        metrics = rec["metrics"]
        if rec.get("fingerprint_schema") != 2:
            metrics.pop("concurrency_stats", None)
            metrics.pop("telemetry", None)
        asset = rel.replace("benchmarks/", "assets/", 1)
        dest = out_dir / asset
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(_json(rec) + "\n", encoding="utf-8")
        rig = rec["rig"]
        c1 = _extract_c1_metrics(metrics)
        conc = _extract_concurrency(metrics)
        prefill = _prefill_rows(metrics)
        # Compatibility fields require the exact prompt length. Use the recorded
        # windows, with their own token counts, for other workloads.
        by_length = {r["prompt_tokens"]: r for r in prefill}
        speedups = {}
        for label, run in (("primary", metrics), ("optional", metrics.get("opt_in_drafter"))):
            if not isinstance(run, dict):
                continue
            speedups[label] = {str(c): _paired_draft_effect(rec, run, c)
                               for c in [1, *(row["c"] for row in _extract_concurrency(run))]}
        tier = _trust(rec)
        if (hybrid and tier == "unverified" and _eligible_for_native_pin(rec)
                and rel in native_pins and raw_sha256 == native_pins[rel]):
            tier = "verified_native"
        title = rig.get("name") or rig.get("label") or rec.get("title") or rec["id"]
        highest_batch = conc[-1] if conc else None
        pf32 = next((r for r in prefill if r.get("window") == "32k"), prefill[-1] if prefill else None)
        c1_undrafted = c1["base_tok_s"]
        if c1_undrafted is None and isinstance(speedups.get("primary", {}).get("1"), Mapping):
            c1_undrafted = speedups["primary"]["1"].get("undrafted_tok_s")
        opt_raw = metrics.get("opt_in_drafter")
        opt_in = None
        if isinstance(opt_raw, Mapping):
            opt_c1_info = _extract_c1_metrics(opt_raw)
            opt_c1 = opt_c1_info["active_tok_s"]
            opt_conc = _extract_concurrency(opt_raw)
            opt_sel = str((opt_raw.get("run_config") or {}).get("drafter_selection") or "DFlash2")
            opt_label = "DFlash2" if "dflash" in opt_sel.lower() else opt_sel
            opt_batch = opt_conc[-1] if opt_conc else None
            opt_in = {
                "name": opt_label,
                "c1_tok_s": opt_c1,
                "c1_workloads": opt_c1_info["workloads"],
                "concurrency": opt_conc,
                "batch": {
                    "c": opt_batch["c"],
                    "agg_tok_s": opt_batch["agg_tok_s"],
                    "agg_method": opt_batch["agg_method"],
                } if opt_batch else None,
            }
        runner = (doc.get("engine") or {}).get("runner")
        card_svg, fidelity_svg = (
            _resolve_card_assets(source_dir, out_dir, rec, rel)
            if hybrid else _render_standalone_card_assets(out_dir, rec, model)
        )
        return {
            "id": rec["id"], "filename": Path(rel).name, "receipt_path": rel,
            "receipt_json": asset, "card_svg": card_svg, "fidelity_svg": fidelity_svg,
            "mode": mode, "model_slug": model["slug"], "model_name": model["name"],
            "quant": model["quant"], "quant_family": model["quant_family"],
            "weights_label": _weights_label(model, doc),
            "title": title, "short_rig": _short_rig_label(mode, hardware, title),
            "trust_tier": tier, "sim": _extract_sim_provenance(rec),
            "facets": _run_facets(mode, hardware),
            "headline": {
                "c1_tok_s": c1["active_tok_s"],
                "c1_workloads": c1["workloads"],
                "c1_undrafted_tok_s": c1_undrafted,
                "batch": {
                    "c": highest_batch["c"],
                    "agg_tok_s": highest_batch["agg_tok_s"],
                    "agg_method": highest_batch["agg_method"],
                } if highest_batch else None,
                "opt_in": {
                    "name": opt_in["name"],
                    "c1_tok_s": opt_in["c1_tok_s"],
                    "c1_workloads": opt_in["c1_workloads"],
                    "batch": opt_in["batch"],
                } if opt_in else None,
                "prefill_32k": {
                    "prompt_tokens": pf32["prompt_tokens"],
                    "cold_tok_s": pf32["cold_tok_s"],
                    "warm_ttft_s": pf32["warm_ttft_s"],
                } if pf32 else None,
            },
            "fidelity": _extract_fidelity(metrics),
            "reproduce": ({"runner": str(runner)} if (not hybrid and isinstance(runner, str) and runner.strip()) else None),
            "hardware": hardware, "prompt_set_epoch": _detect_prompt_set_epoch(rec),
            "kernel_fingerprint": rec.get("kernel_fingerprint"),
            "numerics_fingerprint": rec.get("numerics_fingerprint"),
            "timestamp_utc": rec.get("timestamp_utc"), "date": _date_label(rec.get("timestamp_utc")),
            "parity_status": (metrics.get("parity") or {}).get("status"),
            "metrics": {
                "c1_active_tok_s": c1["active_tok_s"], "c1_base_tok_s": c1["base_tok_s"],
                "c1_dflash2_tok_s": c1["dflash2_tok_s"], "c1_workloads": c1["workloads"],
                "concurrency": conc, "prefill": prefill, "draft_effect": speedups,
                "opt_in": opt_in,
                "prefill_8k_tok_s": by_length.get(8192, {}).get("cold_tok_s"),
                "prefill_32k_tok_s": by_length.get(32768, {}).get("cold_tok_s"),
                "warm_32k_ttft_s": by_length.get(32768, {}).get("warm_ttft_s"),
                **_extract_memory_summary(metrics),
            },
        }

    for model in active_models:
        slug = model["slug"]
        for rel in model.get("measured_receipts", []):
            if not re.fullmatch(r"benchmarks/receipts/[\w.-]+\.json", rel) or rel in allowed_receipt_relpaths:
                raise ValueError("Unexpected or duplicate release receipt path")
            rfile = _file(source_dir, rel)
            doc = _read_doc(rfile)
            pin_sha = _canonical_native_pin_sha256(doc)
            if (doc["topology"]["model"]["id"] != model["upstream_repo"]
                    or doc.get("config", {}).get("model_slug", slug) != slug):
                raise ValueError(f"Receipt identity mismatch: {rel}")
            allowed_receipt_relpaths.add(rel)
            recorded_models.setdefault(slug, []).append(doc["topology"]["model"])
            hw = _infer_receipt_hardware_key(doc, slug)
            mask = hw["local_layer_mask"]
            if mask is not None:
                layers = parse_layer_mask_spec(mask, model_backbone_layers(model))
                spec = str((doc["topology"].get("placement") or {}).get("spec") or "")
                if spec.startswith("mask:") and layers != parse_layer_mask_spec(spec[5:], model_backbone_layers(model)):
                    raise ValueError(f"Conflicting mask sources in {rel}")
                if hw["local_layers"] is None:
                    hw["local_layers"] = len(layers)
                if hw["local_layers"] != len(layers) or hw["rank1_local_layers"] is not None:
                    raise ValueError(f"Inconsistent layer mask in {rel}")
                formatted = format_layer_mask_ranges(layers)
                hw["local_layer_mask"] = formatted
                masks_by_slug.setdefault(slug, {})[formatted] = sorted(layers)
            hybrid_items.append(record(model, doc, rel, "hybrid", hw, raw_sha256=pin_sha))

    if filtered_cat is not None:
        reproduce_by_rel = _extract_preset_reproduce(source_dir, filtered_cat, allowed_receipt_relpaths)
        for item in hybrid_items:
            if item["receipt_path"] in reproduce_by_rel:
                item["reproduce"] = reproduce_by_rel[item["receipt_path"]]

    bl_dir = source_dir / "benchmarks/baselines"
    if bl_dir.is_symlink() or bl_dir.parent.is_symlink():
        raise ValueError("Unexpected baseline directory symlink")
    for path in sorted(bl_dir.glob("*.json")):
        rel = path.relative_to(source_dir).as_posix()
        if not re.fullmatch(r"benchmarks/baselines/[\w.-]+\.json", rel):
            raise ValueError("Unexpected baseline path")
        doc = _read_doc(_file(source_dir, rel), public=False)
        slug = (doc.get("model") or {}).get("slug")
        if slug not in models_by_slug:
            continue
        mode = doc["rig"].get("mode")
        if mode not in ("standalone_mac", "standalone_gpu"):
            raise ValueError("Missing standalone hardware type")
        node, = doc["rig"]["nodes"]
        engine = doc.get("engine") or {}
        draft = engine.get("speculative_decoding")
        gpu = mode == "standalone_gpu"
        hw = {
            "model_slug": slug, "gpus": int(gpu), "mac_count": int(not gpu),
            "gpu_vram_total_gib": node.get("vram_gib"), "mac_ram_gib": node.get("ram_gib", node.get("ram_gb")),
            "device": node.get("chip"), "link_topology": mode, "local_layers": None,
            "max_context": engine.get("context_len") or engine.get("max_context"),
            "slots": engine.get("parallel_slots") or engine.get("max_slots"),
            "offload_mode": engine.get("ple_offload") or engine.get("engram_offload"),
            "drafter_name": _clean_drafter_label(draft) if draft else None,
            "drafter_enabled": not draft.strip().lower().startswith(("none", "exact decode", "undrafted")) if draft else None,
        }
        baseline_items.append(record(models_by_slug[slug], doc, rel, mode, hw))

    all_runs = [*hybrid_items, *baseline_items]
    gpu_counts: dict[str, int] = {}
    mac_counts: dict[str, int] = {}
    for item in all_runs:
        gpu_counts[item["facets"]["gpu"]] = gpu_counts.get(item["facets"]["gpu"], 0) + 1
        mac_counts[item["facets"]["mac"]] = mac_counts.get(item["facets"]["mac"], 0) + 1
    facets_out = {
        "gpu": [
            {"id": fid, "label": label, "count": gpu_counts[fid]}
            for fid, label in _GPU_FACET_ORDER if gpu_counts.get(fid)
        ],
        "mac": [
            {"id": fid, "label": label, "count": mac_counts[fid]}
            for fid, label in _MAC_FACET_ORDER if mac_counts.get(fid)
        ],
    }

    payload = {
        "schema": "hybridafd.pages_receipts.v1",
        "release": release,
        "priors_version": SOLVER_PRIORS_VERSION,
        "models": [
            {
                "slug": str(m["slug"]),
                "name": str(m.get("name") or m["slug"]),
                "quant": str(m.get("quant") or ""),
                "quant_family": str(m.get("quant_family") or ""),
                "total_gib": round(float(m.get("total_gib") or 0.0), 1),
                "standalone_supported": bool(m.get("standalone_supported", False)),
                "public_release": str(m.get("public_release") or release),
                "mask_layers": masks_by_slug.get(str(m["slug"]), {}),
                "fidelity_suite_svg": _resolve_model_fidelity_svg(source_dir, out_dir, m),
                "arch": _build_model_architecture(m, recorded_models.get(m["slug"], [])),
            }
            for m in active_models
        ],
        "facets": facets_out,
        "prompt_set_epochs": {
            f"{length}-tok": f"{length}-token completion budget" for length in (128, 256, 512)
        },
        "hybrid_receipts": hybrid_items,
        "standalone_baselines": baseline_items,
    }
    return payload, allowed_receipt_relpaths


def _band_int_range(point: float | None, band_pct: float | None) -> tuple[int, int] | None:
    if point is None or point <= 0.0:
        return None
    if band_pct is None:
        return None
    bp = float(band_pct) / 100.0
    lo = max(1, int(math.floor(float(point) * (1.0 - bp))))
    hi = max(lo + 1, int(math.ceil(float(point) * (1.0 + bp))))
    return lo, hi


def _hydrate_snapshot(manifest: dict, entry: dict, tier: str) -> dict:
    """Resolve both inline and compact frozen inputs without mutating the source."""
    snap = dict(entry["frozen_snapshots"][tier])
    for field, table in (("cluster", "clusters"), ("fabric", "fabrics"), ("tuning_digest", "tuning_digests")):
        ref = snap.pop(field + "_ref", None)
        if ref is not None:
            if not isinstance(ref, str) or ref not in manifest.get(table, {}):
                raise ValueError(f"Dangling {field} reference")
            value = manifest[table][ref]
            if field in snap and snap[field] != value:
                raise ValueError(f"Conflicting {field} reference")
            snap[field] = value
        if field == "tuning_digest" and snap.get(field) is None and ref is None:
            continue
        if not isinstance(snap.get(field), list if field == "fabric" else dict):
            raise ValueError(f"Missing or invalid {field}")
        _check_data(snap[field])
    digest = compute_inputs_sha256({
        "priors_version": SOLVER_PRIORS_VERSION, "tier": tier, "model_slug": entry["model_slug"],
        "cluster": snap["cluster"], "fabric": snap["fabric"], "candidate": entry["candidate"],
        "tuning_digest": snap.get("tuning_digest"),
    })
    if snap.get("inputs_sha256") != digest:
        raise ValueError(f"{tier} calibration input digest mismatch")
    return snap


def _build_calibration_payload(
    source_dir: Path,
    filtered_cat: Catalog,
    allowed_receipt_relpaths: set[str],
    receipts_payload: Mapping[str, Any],
    *,
    release: str,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    """Run real `predict_benchmark` over release-scoped calibration manifest entries across ALL 3 tiers."""
    manifest_path = _file(source_dir, "tests/fixtures/calibration_manifest.json", optional=True)
    active_slugs = {str(m["slug"]) for m in filtered_cat.models}
    receipt_by_path = {
        str(r["receipt_path"]): r for r in (receipts_payload.get("hybrid_receipts") or [])
    }

    if not manifest_path.is_file():
        empty = {
            "schema": "hybridafd.pages_calibration.v1",
            "release": release,
            "priors_version": SOLVER_PRIORS_VERSION,
            "receipt_count": 0,
            "tiers": {},
        }
        return empty, {}

    manifest = _read_doc(manifest_path, public=False)
    if (manifest.get("schema") != "hybridafd.calibration_manifest.v1"
            or manifest.get("priors_version") != SOLVER_PRIORS_VERSION):
        raise ValueError("Unsupported calibration manifest or priors version")
    adapter = AfdTopologyAdapter()
    graphs = {
        slug: catalog_to_layer_graph(filtered_cat.get_model(slug))
        for slug in sorted(active_slugs)
    }

    entries = [
        e for e in (manifest.get("entries") or [])
        if str(e.get("receipt_path") or "") in allowed_receipt_relpaths
    ]
    if len(entries) != len({e["receipt_path"] for e in entries}):
        raise ValueError("Duplicate calibration receipt")
    for e in entries:
        _check_data(e)
        if e.get("model_slug") != receipt_by_path[e["receipt_path"]]["model_slug"]:
            raise ValueError("Calibration receipt model mismatch")

    tiers_out: dict[str, Any] = {}
    # tier_name -> receipt_id -> predicted vs measured summary
    verified_pred_pairs_by_tier: dict[str, dict[str, dict[str, Any]]] = {}

    for tier_name in ("arch_fallback", "sku_only", "lock_digest"):
        tier_pairs: dict[str, dict[str, Any]] = {}
        verified_pred_pairs_by_tier[tier_name] = tier_pairs
        points_by_metric: dict[str, list[dict[str, Any]]] = {
            "decode_c1_base": [],
            "decode_c1_spec": [],
            "prefill_cold": [],
            "memory_fit": [],
        }

        for entry in entries:
            rrel = str(entry["receipt_path"])
            rpath = _file(source_dir, rrel)
            receipt = _read_doc(rpath)
            rec_meta = receipt_by_path.get(rrel) or {}
            rec_id = str(rec_meta.get("id") or entry.get("run_id") or rpath.stem)
            slug = str(entry["model_slug"])
            graph = graphs[slug]
            gt = entry.get("ground_truth") or {}
            pf_specs = gt.get("prefill") or []
            prompt_lengths = [int(s["prompt_tokens"]) for s in pf_specs] or [8192, 32768]
            for pspec in pf_specs:
                prefix = pspec["path"].rsplit(".", 1)[0]
                if _resolve_json_path(receipt, prefix + ".prompt_tokens") != pspec["prompt_tokens"]:
                    raise ValueError("Calibration prompt length mismatch")

            snap = _hydrate_snapshot(manifest, entry, tier_name)
            digest_obj = snap.get("tuning_digest")
            td_map = {"mac0": digest_obj} if digest_obj is not None else None
            cand = dict(entry["candidate"])
            cand["_prompt_lengths"] = prompt_lengths

            pred = predict_benchmark(
                snap["cluster"],
                snap["fabric"],
                graph,
                adapter,
                cand,
                tuning_digests=td_map,
                calibration_tier=tier_name,
                prompt_lengths=prompt_lengths,
            )

            sim_meta = rec_meta.get("sim")
            common_meta: dict[str, Any] = {
                "receipt_id": rec_id,
                "model_slug": slug,
                "model_name": str(rec_meta.get("model_name") or slug),
                "title": str(rec_meta.get("title") or rec_id),
                "trust_tier": rec_meta.get("trust_tier") or "unverified",
                "inputs_sha256": snap["inputs_sha256"],
                "sim_summary": (
                    f"{sim_meta.get('host_device') or 'Host unavailable'}"
                    + (f" · {sim_meta.get('cap_gib')} GiB cap" if sim_meta.get("cap_gib") else "")
                    + (f" · {sim_meta.get('caveat')}" if sim_meta.get("caveat") else "")
                ) if isinstance(sim_meta, Mapping) else None,
            }

            base_gt = _resolve_json_path(receipt, gt["base_c1_path"]) if gt.get("base_c1_path") else None
            if isinstance(base_gt, (int, float)) and float(base_gt) > 0:
                p_val = float(pred["decode_c1"]["base"]["tok_s"])
                bp = float(pred["decode_c1"]["base"]["band_pct"])
                m_val = float(base_gt)
                lo, hi = _band_int_range(p_val, bp) or (int(round(p_val)), int(round(p_val)))
                # Strict continuous predicted-centered band check (never inflated by integer rounding)
                inside_band = abs(m_val - p_val) <= p_val * (bp / 100.0)
                rel_pred = abs(m_val - p_val) / p_val * 100.0
                abs_err = abs(p_val - m_val) / m_val * 100.0
                points_by_metric["decode_c1_base"].append({
                    **common_meta,
                    "measured": round(m_val, 1),
                    "predicted": round(p_val, 1),
                    "band_pct": round(bp, 1),
                    "disp_lo": lo,
                    "disp_hi": hi,
                    "abs_err_pct": round(abs_err, 1),
                    "rel_to_pred_pct": round(rel_pred, 1),
                    "inside_band": inside_band,
                    "unit": "tok/s",
                })
                pair = tier_pairs.setdefault(rec_id, {"receipt_id": rec_id, "tier": tier_name})
                pair.update({
                    "base_pred_lo": lo,
                    "base_pred_hi": hi,
                    "base_meas": round(m_val, 1),
                })

            spec_gt = _resolve_json_path(receipt, gt["spec_c1_path"]) if gt.get("spec_c1_path") else None
            if (
                isinstance(spec_gt, (int, float))
                and float(spec_gt) > 0
                and isinstance(pred["decode_c1"].get("speculative"), Mapping)
            ):
                p_val = float(pred["decode_c1"]["speculative"]["tok_s"])
                bp = float(pred["decode_c1"]["speculative"]["band_pct"])
                m_val = float(spec_gt)
                lo, hi = _band_int_range(p_val, bp) or (int(round(p_val)), int(round(p_val)))
                inside_band = abs(m_val - p_val) <= p_val * (bp / 100.0)
                rel_pred = abs(m_val - p_val) / p_val * 100.0
                abs_err = abs(p_val - m_val) / m_val * 100.0
                points_by_metric["decode_c1_spec"].append({
                    **common_meta,
                    "measured": round(m_val, 1),
                    "predicted": round(p_val, 1),
                    "band_pct": round(bp, 1),
                    "disp_lo": lo,
                    "disp_hi": hi,
                    "abs_err_pct": round(abs_err, 1),
                    "rel_to_pred_pct": round(rel_pred, 1),
                    "inside_band": inside_band,
                    "unit": "tok/s",
                })
                pair = tier_pairs.setdefault(rec_id, {"receipt_id": rec_id, "tier": tier_name})
                pair.update({
                    "spec_pred_lo": lo,
                    "spec_pred_hi": hi,
                    "spec_meas": round(m_val, 1),
                })

            pf_by_len = {int(r["prompt_tokens"]): r for r in (pred.get("prefill") or [])}
            for pspec in pf_specs:
                ptok = int(pspec["prompt_tokens"])
                pf_gt = _resolve_json_path(receipt, pspec["path"])
                if isinstance(pf_gt, (int, float)) and float(pf_gt) > 0 and ptok in pf_by_len:
                    row_p = pf_by_len[ptok]
                    p_val = float(row_p["cold_tok_s"])
                    bp = float(row_p["band_pct"])
                    m_val = float(pf_gt)
                    lo, hi = _band_int_range(p_val, bp) or (int(round(p_val)), int(round(p_val)))
                    inside_band = abs(m_val - p_val) <= p_val * (bp / 100.0)
                    rel_pred = abs(m_val - p_val) / p_val * 100.0
                    abs_err = abs(p_val - m_val) / m_val * 100.0
                    points_by_metric["prefill_cold"].append({
                        **common_meta,
                        "prompt_tokens": ptok, "prompt_label": f"{ptok:,} tokens",
                        "measured": round(m_val, 1),
                        "predicted": round(p_val, 1),
                        "band_pct": round(bp, 1),
                        "disp_lo": lo,
                        "disp_hi": hi,
                        "abs_err_pct": round(abs_err, 1),
                        "rel_to_pred_pct": round(rel_pred, 1),
                        "inside_band": inside_band,
                        "unit": "tok/s",
                    })

            mem_nodes = _resolve_json_path(receipt, gt["memory_nodes_path"]) if gt.get("memory_nodes_path") else []
            mem_nodes = mem_nodes or []
            gpu_gt = sum(float(n["peak_gib"]) for n in mem_nodes if isinstance(n, Mapping) and n.get("kind") == "cuda")
            gpu_pred = sum(
                float(v["device_peak_gib"]) for k, v in (pred.get("node_memory_gib") or {}).items() if k.startswith("gpu")
            )
            if gpu_gt > 0.0 and "gpu0" in (pred.get("node_memory_gib") or {}):
                bp = float(pred["node_memory_gib"]["gpu0"]["band_pct"])
                inside_band = abs(gpu_gt - gpu_pred) <= gpu_pred * (bp / 100.0)
                rel_pred = abs(gpu_gt - gpu_pred) / gpu_pred * 100.0
                abs_err = abs(gpu_pred - gpu_gt) / gpu_gt * 100.0
                points_by_metric["memory_fit"].append({
                    **common_meta,
                    "node_kind": "GPU VRAM",
                    "measured": round(gpu_gt, 2),
                    "predicted": round(gpu_pred, 2),
                    "band_pct": round(bp, 1),
                    "disp_lo": round(gpu_pred * (1.0 - bp / 100.0), 1),
                    "disp_hi": round(gpu_pred * (1.0 + bp / 100.0), 1),
                    "abs_err_pct": round(abs_err, 2),
                    "rel_to_pred_pct": round(rel_pred, 2),
                    "inside_band": inside_band,
                    "unit": "GiB",
                })
            mac_ns = [n for n in mem_nodes if isinstance(n, Mapping) and n.get("kind") == "metal"]
            if mac_ns and not entry.get("replicated_mac_weights") and "mac0" in (pred.get("node_memory_gib") or {}):
                mac_gt = float(mac_ns[0]["peak_gib"])
                mac_pred = float(pred["node_memory_gib"]["mac0"]["device_peak_gib"])
                bp = float(pred["node_memory_gib"]["mac0"]["band_pct"])
                inside_band = abs(mac_gt - mac_pred) <= mac_pred * (bp / 100.0)
                rel_pred = abs(mac_gt - mac_pred) / mac_pred * 100.0
                abs_err = abs(mac_pred - mac_gt) / mac_gt * 100.0
                points_by_metric["memory_fit"].append({
                    **common_meta,
                    "node_kind": "Mac Wired",
                    "measured": round(mac_gt, 2),
                    "predicted": round(mac_pred, 2),
                    "band_pct": round(bp, 1),
                    "disp_lo": round(mac_pred * (1.0 - bp / 100.0), 1),
                    "disp_hi": round(mac_pred * (1.0 + bp / 100.0), 1),
                    "abs_err_pct": round(abs_err, 2),
                    "rel_to_pred_pct": round(rel_pred, 2),
                    "inside_band": inside_band,
                    "unit": "GiB",
                })

        summary: dict[str, Any] = {}
        all_hits = 0
        all_tot = 0
        nat_hits = 0
        nat_tot = 0
        sim_hits = 0
        sim_tot = 0
        for mkey, pts in points_by_metric.items():
            errs = [float(p["abs_err_pct"]) for p in pts]
            hits = sum(1 for p in pts if p["inside_band"])
            tot = len(pts)
            all_hits += hits
            all_tot += tot
            for p in pts:
                if p.get("trust_tier") == "verified_sim":
                    sim_tot += 1
                    if p["inside_band"]:
                        sim_hits += 1
                elif p.get("trust_tier") == "verified_native":
                    nat_tot += 1
                    if p["inside_band"]:
                        nat_hits += 1
            summary[mkey] = {
                "count": tot,
                "hits": hits,
                "coverage_pct": round(100.0 * hits / tot, 1) if tot else None,
                "mape_pct": round(statistics.mean(errs), 1) if errs else None,
                "medae_pct": round(statistics.median(errs), 2) if errs else None,
            }
        summary["overall"] = {
            "count": all_tot,
            "hits": all_hits,
            "coverage_pct": round(100.0 * all_hits / all_tot, 1) if all_tot else None,
            "native_hits": nat_hits,
            "native_count": nat_tot,
            "sim_hits": sim_hits,
            "sim_count": sim_tot,
            "unverified_hits": all_hits - nat_hits - sim_hits,
            "unverified_count": all_tot - nat_tot - sim_tot,
        }
        tiers_out[tier_name] = {
            "summary": summary,
            "metrics": points_by_metric,
        }

    cal_payload = {
        "schema": "hybridafd.pages_calibration.v1",
        "release": release,
        "priors_version": SOLVER_PRIORS_VERSION,
        "receipt_count": len(entries),
        "tiers": tiers_out,
    }
    return cal_payload, verified_pred_pairs_by_tier


class PlanTables:
    """Lossless column tables for repeated planner objects and lists.

    Group by ordered keys or list length. Keep lists of references separate
    from scalar lists of the same length so indices stay delta-encodable.
    Only containers become [table, row] references. Scalar null, false, 0,
    empty containers, and the original list order all survive round trips.
    """

    def __init__(self) -> None:
        self.tables: list[Any] = []
        self._shapes: dict[Any, tuple[int, dict[str, int]]] = {}

        self.hash_inputs: dict[str, str] = {}

    def observe(self, snapshot, canonical, digest):
        if "policy_version" in snapshot or ("cluster" in snapshot and "graph" in snapshot):
            self.hash_inputs[digest] = canonical

    def _digest_column(self, names, cols, name, column):
        """Intern canonical JSON members, preserving the solver's numeric spelling.

        These fingerprints have high entropy but their public inputs repeat.
        Reuse an aligned placements column only when its full contents match.
        """
        if (len(column) < 128 or name not in {"request_id", "prediction_inputs_sha256"}
                or not all(isinstance(v, str) and v in self.hash_inputs for v in column)):
            return column
        result = {"rows": []}
        placements = None
        if name == "request_id" and "request" in names:
            refs = cols[names.index("request")]
            if refs and isinstance(refs[0], list):
                table = refs[0][0]
                keys, values = self.tables[table]
                if (keys and "placements_sha256" in keys
                        and all(ref == [table, i] for i, ref in enumerate(refs))):
                    index = keys.index("placements_sha256")
                    if len(values[index]) == len(column):
                        result["placement_column"] = [table, index]
                        placements = values[index]
        def canonical(value):
            return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
        pieces = {}
        for i, digest in enumerate(column):
            obj = json.loads(self.hash_inputs[digest])
            _check_data(obj)
            row = []
            for k, value in obj.items():
                if placements is not None and k == "placements_sha256":
                    if value != placements[i]:
                        raise ValueError("Mismatched placement digest")
                    row.append(-1)
                else:
                    part = canonical(k) + ":" + canonical(value)
                    row.append(pieces.setdefault(part, len(pieces)))
            result["rows"].append(row)
        result["pieces"] = list(pieces)
        if len(gzip.compress(_json(result).encode())) >= len(gzip.compress(_json(column).encode())):
            return column
        if _restore_digests(result, self.tables) != column:
            raise ValueError("Planner fingerprint round trip failed")
        return result

    def add(self, value: Any) -> Any:
        if isinstance(value, dict):
            shape, children = tuple(value), value.values()
        elif isinstance(value, (list, tuple)):
            refs = all(isinstance(v, (dict, list, tuple)) for v in value)
            shape, children = (None, len(value), refs), value
        else:
            return value
        if shape not in self._shapes:
            self._shapes[shape] = len(self.tables), {}
            self.tables.append([list(value) if isinstance(value, dict) else None, [[] for _ in value]])
        table, index = self._shapes[shape]
        cells = [self.add(v) for v in children]
        # Python numeric equality conflates booleans, integers, and floats.
        key = _json(cells)
        if key not in index:
            index[key] = len(index)
            for column, cell in zip(self.tables[table][1], cells):
                column.append(cell)
        return [table, index[key]]

    def packed(self) -> list:
        """Delta-code reference columns. Sequential rows often become runs of +1."""
        def pack(column):
            # Long repeated labels otherwise dominate the uncompressed transfer.
            if len(column) >= 16 and all(v is None or isinstance(v, str) for v in column):
                values = list(dict.fromkeys(column))
                if len(values) <= 32:
                    ids = {v: i for i, v in enumerate(values)}
                    group = {"values": values, "indices": [ids[v] for v in column]}
                    if len(_json(group)) < len(_json(column)):
                        return group
            if not any(column) or not all(v is None or isinstance(v, list) for v in column):
                return column
            previous = {}
            types, deltas = [], []
            for ref in column:
                table, row = ref or (None, 0)
                types.append(table)
                deltas.append(row - previous.get(table, 0))
                previous[table] = row
            return {"tables": types, "deltas": deltas}

        return [[names, [self._digest_column(names, cols, names[j], c)
                         if names and names[j] in {"prediction_inputs_sha256", "request_id"}
                         else c if names and names[j] == "placements_sha256"
                         else pack(c) for j, c in enumerate(cols)]] for names, cols in self.tables]


def _restore_digests(column: dict, tables: list) -> list[str]:
    parts, rows = column.get("pieces"), column.get("rows")
    if (not isinstance(parts, list) or not all(isinstance(p, str) for p in parts)
            or not isinstance(rows, list) or len(rows) > 100_000):
        raise ValueError("Invalid plan digest data")
    placements = None
    if "placement_column" in column:
        ref = column["placement_column"]
        if (not isinstance(ref, list) or len(ref) != 2 or any(type(k) is not int or k < 0 for k in ref)
                or ref[0] >= len(tables)):
            raise ValueError("Invalid placement reference")
        keys, cols = tables[ref[0]]
        if (not keys or ref[1] >= len(keys) or keys[ref[1]] != "placements_sha256"
                or ref[1] >= len(cols) or not isinstance(cols[ref[1]], list)
                or len(cols[ref[1]]) != len(rows)):
            raise ValueError("Invalid placement column")
        placements = cols[ref[1]]
    out = []
    budget = 128 * 1024 * 1024
    for i, row in enumerate(rows):
        if not isinstance(row, list) or not 0 < len(row) <= 256:
            raise ValueError("Invalid plan digest row")
        fields = []
        for j in row:
            if type(j) is int and 0 <= j < len(parts):
                field = parts[j]
            elif (type(j) is int and j == -1 and placements is not None
                  and isinstance(placements[i], str) and re.fullmatch("[a-f0-9]{64}", placements[i])):
                field = '"placements_sha256":"' + placements[i] + '"'
            else:
                raise ValueError("Invalid plan digest member")
            budget -= len(field) + 1
            if budget < 0:
                raise ValueError("Oversized digest inputs")
            fields.append(field)
        out.append(hashlib.sha256(("{" + ",".join(fields) + "}").encode()).hexdigest())
    return out


def hydrate_plan_tables(tables: list) -> list:
    """Restore column references once before decoding multiple requests."""
    def unpack(column):
        if isinstance(column, list):
            return column
        if "pieces" in column:
            return _restore_digests(column, tables)
        if "values" in column:
            values = column["values"]
            if (not all(v is None or isinstance(v, str) for v in values)
                    or not all(type(i) is int and 0 <= i < len(values) for i in column["indices"])):
                raise ValueError("Invalid plan label index")
            return [values[i] for i in column["indices"]]
        if len(column["tables"]) != len(column["deltas"]):
            raise ValueError("Truncated plan reference column")
        previous = {}
        refs = []
        for table, delta in zip(column["tables"], column["deltas"]):
            row = previous.get(table, 0) + delta
            refs.append([table, row] if table is not None else None)
            previous[table] = row
        return refs

    return [[names, [unpack(c) for c in cols]] for names, cols in tables]


def decode_plan(tables: list, ref: list) -> dict[str, Any]:
    """Reference decoder used by offline parity checks. See decodePlan in app.js."""
    budget = 100_000

    def expand(v: Any, depth: int) -> Any:
        nonlocal budget
        budget -= 1
        if budget < 0 or depth > 64 or isinstance(v, dict):
            raise ValueError("Malformed plan reference")
        if not isinstance(v, list):
            return v
        if len(v) != 2 or any(type(n) is not int or n < 0 for n in v):
            raise ValueError("Invalid plan reference")
        table, row = v
        if table >= len(tables):
            raise ValueError("Unknown plan table")
        names, columns = tables[table]
        if row >= (len(columns[0]) if columns else 1):
            raise ValueError("Unknown plan row")
        values = [expand(column[row], depth + 1) for column in columns]
        return values if names is None else dict(zip(names, values))

    return expand(ref, 0)


def _plan(parser: argparse.ArgumentParser, catalog: Catalog, flags: list[str]) -> dict[str, Any]:
    """The same parser, decision, typed error envelope and commands as the offline CLI."""
    argv = ["plan", *flags, "--json"]
    args = parser.parse_args(argv)
    try:
        payload = plan_cmd.run_plan_cmd(args, catalog=catalog)
    except HybridAFDError as exc:
        payload = exc.to_dict()
    result = payload if payload.get("ok") else payload.get("details", {})
    for key, schema in (("plan_decision", schemas.PLAN_DECISION_SCHEMA),
                        ("fidelity_pareto", schemas.FIDELITY_PARETO_SCHEMA),
                        ("finalist_deck", schemas.FINALIST_DECK_SCHEMA)):
        block = result.get(key)
        if block is not None and (not isinstance(block, dict) or block.get("schema") != schema):
            raise ValueError(f"Incompatible {key} schema")
    return {"argv": argv, "payload": payload}


def _requests():
    """The public grid. Goals participate in placement, including failures."""
    for gpu in GPU_PROFILES:
        gpu_flags = ["--vram", str(int(gpu["vram_gib"])), "--gpu-arch", gpu["gpu_arch"],
                     "--gpu-sku", gpu["gpu_sku"], "--host-ram", str(int(gpu["host_ram_gib"]))]
        if gpu["standalone"]:
            yield "standalone", "gpu|" + gpu["id"], "balanced", ["--standalone", "gpu", "--model", "auto", *gpu_flags]
        for mac in MAC_PROFILES:
            for count in ((1, 2) if mac["supports_ep2"] else (1,)):
                for link in LINK_PROFILES:
                    if link["ep2_only"] and count != 2:
                        continue
                    key = "|".join((gpu["id"], mac["id"], str(count), link["id"]))
                    flags = [
                        "--model", "auto", *gpu_flags, "--gpus", str(gpu["gpus"]),
                        "--mac-ram", str(int(mac["mac_ram_gib"])), "--mac-sku", mac["mac_sku"],
                        "--mac-count", str(count), "--link-class", link["link_class"],
                        "--link-topology", link["link_topology"], "--engram-offload", "auto",
                    ]
                    for goal in plan_cmd.PHYSICS_GOALS:
                        yield "hybrid", key, goal, [*flags, "--goal", goal]
    for mac in MAC_PROFILES:
        yield "standalone", "mac|" + mac["id"], "balanced", [
            "--standalone", "mac", "--model", "auto", "--mac-ram", str(int(mac["mac_ram_gib"])),
            "--mac-sku", mac["mac_sku"],
        ]


def _build_predictions_payload(
    filtered_cat: Catalog,
    receipts_payload: Mapping[str, Any],
    verified_pred_pairs_by_tier: Mapping[str, Mapping[str, dict[str, Any]]],
    *,
    release: str,
) -> dict[str, Any]:
    profiles = load_link_baselines()["classes"]
    links = []
    for lp in LINK_PROFILES:
        spec = profiles[lp["link_class"]]
        links.append({
            **lp, "striped": lp["link_topology"] in plan_cmd.DUAL_LINK_TOPOLOGIES,
            "bw_gb_s": spec.get("expected_bw_bidir_GB_s"), "rtt_us": spec.get("expected_rtt_p50_us"),
            "link_gbps": spec.get("nominal_gbps"), "mtu": spec.get("default_mtu"),
        })

    parser = build_parser()
    defaults = parser.parse_args(["plan", "--json"])
    store = PlanTables()
    grid: dict[str, dict] = {"hybrid": {}, "standalone": {}, "presets": {}}
    public = {r["receipt_path"] for r in receipts_payload["hybrid_receipts"]}
    slugs = {m["slug"] for m in filtered_cat.models}
    masks = {}

    def register_mask(slug, split):
        mask = split.get("local_layer_mask")
        if mask is None:
            return
        n = model_backbone_layers(filtered_cat.get_model(slug))
        indices = parse_layer_mask_spec(mask, n)
        if len(indices) != split.get("local_layers") or split.get("rank1_local_layers") is not None:
            raise ValueError("Conflicting mask and layer placement")
        masks.setdefault(slug, {})[mask] = sorted(indices)

    for rec in receipts_payload["hybrid_receipts"]:
        register_mask(rec["model_slug"], rec["hardware"])

    def add(section, key, goal, flags):
        with observe_input_hashes(store.observe):
            cell = _plan(parser, filtered_cat, flags)
        payload = cell["payload"]
        _check_data(payload)
        result = payload if payload["ok"] else payload.get("details", {})
        rows = [*result.get("candidates", []), result.get("selected"), result.get("plan")]
        for row in filter(None, rows):
            if row.get("model") not in slugs:
                raise ValueError("Planner returned an out-of-release model")
            register_mask(row["model"], row.get("split", {}))
            receipt = (row.get("performance") or {}).get("receipt")
            if receipt and receipt not in public:
                raise ValueError("Planner returned an out-of-release receipt")
        grid[section].setdefault(key, {})[goal] = store.add(cell)

    # The CLI resolves tuning tables and preset receipts relative to its module
    # root. A separate source stage must never pick up files in the developer tree.
    source_dir = filtered_cat.path.parent.parent
    tuning = source_dir / "tuning"
    if tuning.is_symlink() or any(p.is_symlink() for p in tuning.glob("*.json")):
        raise ValueError("Unsafe tuning source")
    original_root = plan_cmd.REPO_ROOT
    original_evidence_root = plan_evidence.REPO_ROOT
    try:
        plan_cmd.REPO_ROOT = plan_evidence.REPO_ROOT = source_dir
        for request in _requests():
            add(*request)
        presets = _plan(parser, filtered_cat, ["--list-presets"])["payload"]["presets"]
        for preset in presets:
            if preset["receipt"] not in public:
                raise ValueError("Unexpected preset receipt")
            add("presets", preset["name"], "balanced", ["--preset", preset["name"]])
    finally:
        plan_cmd.REPO_ROOT = original_root
        plan_evidence.REPO_ROOT = original_evidence_root

    packed = store.packed()
    if hydrate_plan_tables(packed) != store.tables:
        raise ValueError("Packed planner tables failed the round trip")
    return {
        "schema": "hybridafd.pages_predictions.v1",
        "release": release, "priors_version": SOLVER_PRIORS_VERSION,
        "models": [{**m, "mask_layers": masks.get(m["slug"], {})} for m in receipts_payload["models"]],
        "preset_profiles": [{k: p[k] for k in ("name", "description", "receipt")} for p in presets],
        "gpu_profiles": list(GPU_PROFILES),
        "mac_profiles": [{**m, "wired_cap_gib": usable_mac_wired_gib(m["mac_ram_gib"])} for m in MAC_PROFILES],
        "link_profiles": links,
        "goals": list(plan_cmd.PHYSICS_GOALS),
        "report_options": [attr for attr in ("fidelity_report", "speed_metric", "finalists")
                           if hasattr(defaults, attr)],
        "verified_pairs_by_tier": verified_pred_pairs_by_tier,
        "tables": packed, **grid,
    }


SHELL_FILES = ("index.html", "styles.css", "app.js", "fabric-view.js", ".nojekyll")
FABRIC_COMPONENT_FILES = ("core.js", "fabric.js")
DATA_ROOTS = ("receipts",)


def _copy_static_shell(source_dir: Path, out_dir: Path) -> None:
    """Never resolve missing stage inputs from another working tree."""
    for fname in SHELL_FILES:
        shutil.copyfile(_file(source_dir, f"site/{fname}"), out_dir / fname)
    (out_dir / "components").mkdir()
    for name in FABRIC_COMPONENT_FILES:
        src = _file(source_dir, f"dashboard/ui/components/{name}")
        shutil.copyfile(src, out_dir / "components" / name)


def _source_hash(roots: dict) -> str:
    """Bind the three normalized documents to one release and evidence set."""
    digest = hashlib.sha256()
    for name in DATA_ROOTS:
        source = {k: v for k, v in roots[name].items() if k != "source_sha256"}
        digest.update((_json(source) + "\n").encode())
    return digest.hexdigest()


def verify_built_site(
    out_dir: Path,
    *,
    max_gzip_bytes: int = MAX_DATA_GZIP_BYTES,
    forbidden_slugs: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify gzipped JSON budget, zero broken links, and zero lab/privacy leaks across all output files."""
    errors: list[str] = []
    data_dir = out_dir / "data"
    total_raw = 0
    total_gz = 0
    file_sizes: dict[str, dict[str, int]] = {}

    if out_dir.is_symlink() or any(p.is_symlink() for p in out_dir.rglob("*")):
        raise ValueError("Unexpected symlink in Pages output")
    roots = {}
    for fp in sorted(data_dir.rglob("*.json")):
        raw = fp.read_bytes()
        gz = gzip.compress(raw, compresslevel=9, mtime=0)
        total_raw += len(raw)
        total_gz += len(gz)
        fname = fp.relative_to(data_dir).as_posix()
        file_sizes[fname] = {"raw_bytes": len(raw), "gzip_bytes": len(gz)}
        try:
            doc = _read_doc(fp)
            if fname in {name + ".json" for name in DATA_ROOTS}:
                roots[fp.stem] = doc
        except (ValueError, TypeError, RecursionError) as exc:
            errors.append(f"Invalid data in {fname}: {exc}")

    if total_gz > max_gzip_bytes:
        errors.append(f"Gzipped JSON data payload {total_gz} bytes exceeds limit {max_gzip_bytes} bytes")
    if set(roots) != set(DATA_ROOTS):
        errors.append("Missing generated data root")
    else:
        fingerprint = _source_hash(roots)
        release = roots["receipts"].get("release")
        if not isinstance(release, str) or not re.fullmatch(r"\d+\.\d+\.\d+", release):
            errors.append("Missing final release")
        for name, doc in roots.items():
            if (doc.get("schema") != f"hybridafd.pages_{name}.v1" or doc.get("release") != release
                    or doc.get("priors_version") != SOLVER_PRIORS_VERSION or doc.get("source_sha256") != fingerprint):
                errors.append(f"Mismatched schema, release, priors or source in {name}")

    def check_link(ref: str, origin: str):
        try:
            _file(out_dir, ref)
        except (ValueError, FileNotFoundError):
            errors.append(f"Broken or unsafe relative asset in {origin}: {ref!r}")

    for rel in (*SHELL_FILES, "tokens.css", "components/core.js", "components/fabric.js"):
        check_link(rel, "static site")
    index = out_dir / "index.html"
    if index.is_file():
        html = index.read_text(encoding="utf-8")
        for attr, ref in re.findall(r"""(?i)\b(href|src)\s*=\s*["']([^"']*)["']""", html):
            if attr.lower() == "href" and (ref.startswith("#") or ref == "https://github.com/swbiggart/HybridAFD"):
                continue
            check_link(ref, "index.html")

    rec_doc = roots.get("receipts", {})
    for group in ("hybrid_receipts", "standalone_baselines"):
        for item in rec_doc.get(group) or []:
            for key in ("card_svg", "fidelity_svg", "receipt_json"):
                rel = item.get(key)
                if key == "receipt_json" or rel is not None:
                    if not isinstance(rel, str) or not rel.startswith("assets/"):
                        errors.append(f"Invalid {key} path")
                    else:
                        check_link(rel, key)
    for model_item in rec_doc.get("models") or []:
        fsvg = model_item.get("fidelity_suite_svg")
        if fsvg is not None:
            if not isinstance(fsvg, str) or not fsvg.startswith("assets/models/"):
                errors.append("Invalid fidelity_suite_svg path")
            else:
                check_link(fsvg, "fidelity_suite_svg")

    tok_p = out_dir / "tokens.css"
    if tok_p.is_file():
        tok_txt = tok_p.read_text(encoding="utf-8")
        for req_var in ("--node-0:", "--node-1:", "--wire:", "--pkt:", "--grat:", "--grat-2:"):
            if req_var not in tok_txt:
                errors.append(f"tokens.css missing required fabric variable {req_var}")

    # Scan ALL built text artifacts (JSON, SVG, HTML, CSS, JS) for private/lab leaks
    _lab_model_pat = "|".join([
        "glm[-_ ]?" + "5\\.?3(?![-_ ]?flash)",
        "minimax[-_ ]?" + "m2\\.?5",
        "qwen3[-_ ]?" + "coder",
        "qwen3\\.?5[-_ ]?" + "397b",
        "2p9" + "bpw",
    ])
    leak_rules: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("private_ip_172", re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+\b")),
        ("private_ip_192", re.compile(r"\b192\.168\.\d+\.\d+\b")),
        ("private_ip_10", re.compile(r"\b10\.\d+\.\d+\.\d+\b")),
        ("lan_host", re.compile(r"\b[A-Za-z0-9_-]+\.(?:lan|local)\b", re.I)),
        ("home_path", re.compile(r"(?:/Users/|/home/|/Volumes/)[A-Za-z0-9._-]+/|/srv/(?:backup|llm)/")),
        ("secret", re.compile(r"\b(?:ghp_\w{20,}|github_pat_\w{12,}|hf_[A-Za-z0-9]{12,}|sk-[\w-]{16,}|AKIA[0-9A-Z]{16})\b")),
        ("lab_repo", re.compile("HybridAFD" + "-lab")),
        ("lab_model", re.compile(_lab_model_pat, re.IGNORECASE)),
    )
    ui_jargon_rx = re.compile(
        r"\b(?:Flagship|Halo|Consumer|Prosumer|Roadmap|Gate\s+5|HybridAFD\s+Studio|Live\s+Studio|Tier\s+[13]|"
        r"beast\s+mode|Tessera|sku\s+only|Projected|Calibration)\b|"
        r"(?<!text-)\banchors?\b",
        re.IGNORECASE,
    )
    data_projected_rx = re.compile(r'"(?:predicted_benchmark|band_pct)"')
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".json", ".svg", ".html", ".css", ".js"}:
            continue
        rel = p.relative_to(out_dir).as_posix()
        txt = p.read_text(encoding="utf-8")
        for rname, rx in leak_rules:
            m = rx.search(txt)
            if m is not None:
                errors.append(f"{rel} [{rname}] blocked private content")
        for slug in forbidden_slugs:
            if slug and slug in txt:
                errors.append(f"{rel} [lab_only_slug] leaked {slug!r}")
        if p.suffix.lower() in {".html", ".css", ".js"}:
            m_ui = ui_jargon_rx.search(txt)
            if m_ui is not None:
                errors.append(f"{rel} [ui_copy_hygiene] forbidden term {m_ui.group(0)!r}")
        if rel.startswith("data/"):
            m_proj = data_projected_rx.search(txt)
            if m_proj is not None:
                errors.append(f"{rel} [measured_only] forbidden projected key {m_proj.group(0)!r}")
        if p.suffix.lower() == ".css" and re.search(r"@import|\\|(?:url|image(?:-set)?|src)\s*\(", txt, re.I):
            errors.append(f"{rel} [static_only] unexpected style resource")
        if p.suffix.lower() == ".js":
            for module in re.findall(r"""(?<![\w-])(?:from|import)\s*["']([^"']+)["']""", txt):
                if not module.startswith("./"):
                    errors.append(f"{rel} [static_only] unexpected import")
                else:
                    check_link((p.parent / module).relative_to(out_dir).as_posix(), rel)
            requests = re.findall(r"""\bfetch\s*\(\s*([^)]*)\)""", txt)
            allowed = {f'"./data/{name}.json"' for name in DATA_ROOTS}
            if ("/api/" in txt or re.search(r"\b(?:import\s*\(|XMLHttpRequest|WebSocket|sendBeacon\b)", txt)
                    or any(req.strip() not in allowed for req in requests)):
                errors.append(f"{rel} [static_only] unexpected data source")
        if rel.startswith(("data/", "assets/cards/", "assets/models/")):
            m_b32 = _B32_CLEAN_RX.search(txt)
            if m_b32 is not None:
                errors.append(f"{rel} [b32_badge] leaked {m_b32.group(0)!r}")

    return {
        "ok": not errors,
        "errors": errors,
        "total_raw_bytes": total_raw,
        "total_gzip_bytes": total_gz,
        "files": file_sizes,
    }


def build_pages_site(
    *,
    source_dir: Path = REPO_ROOT,
    site_src_dir: Path | None = None,
    out_dir: Path = REPO_ROOT / "_site",
    release: str | None = None,
    compact: bool = True,
    check: bool = True,
) -> dict[str, Any]:
    """Keep historical checked callers compatible. All output must pass verification."""
    if check is not True:
        raise ValueError("Pages verification cannot be disabled")
    src_root = Path(source_dir).resolve(strict=True)
    if site_src_dir is not None and Path(site_src_dir).resolve() != src_root / "site":
        raise ValueError("Static files must come from the same source directory")
    target = Path(out_dir).absolute()
    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        raise ValueError("Choose an empty output directory")
    version = _file(src_root, "VERSION").read_text(encoding="utf-8").strip().removeprefix("v")
    release = (release or version).strip().removeprefix("v")
    if not parse_version(release)[3] or parse_version(release) > parse_version(version):
        raise ValueError("Expected a shipped final release")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".pages-") as tmp:
        out_root = Path(tmp)
        metadata = _build(src_root, out_root, release, compact)
        out_root.replace(target)
    return {**metadata, "out_dir": str(target)}


def _build(src_root: Path, out_root: Path, release: str, compact: bool) -> dict[str, Any]:
    # Collect lab_only slugs from source catalog before filtering so verify_built_site proves zero leak
    raw_cat_doc = _read_doc(_file(src_root, "models/catalog.json"), public=False)
    forbidden_slugs = sorted({
        str(m["slug"]) for m in (raw_cat_doc.get("models") or [])
        if isinstance(m, Mapping) and (
            bool(m.get("lab_only", False))
            or not m.get("public_release")
            or parse_version(str(m.get("public_release"))) > parse_version(release)
        )
    })

    filtered_cat_dict, active_models = _filter_catalog_for_release(src_root, release)
    filtered_cat = Catalog(filtered_cat_dict, path=src_root / "models" / "catalog.json")

    data_dir = out_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy static frontend shell + canonical fabric modules + generate tokens.css from cli/palette.py
    _copy_static_shell(src_root, out_root)
    (out_root / "tokens.css").write_text(generate_tokens_css(), encoding="utf-8")

    # 2. Emit release-scoped receipts.json + SVG cards + scrubbed raw receipts (measured-only)
    receipts_payload, _allowed_receipts = _build_receipts_payload(
        src_root,
        out_root,
        active_models,
        release=release,
        filtered_cat=filtered_cat,
    )

    roots = {"receipts": receipts_payload}
    fingerprint = _source_hash(roots)
    for name, doc in roots.items():
        doc["source_sha256"] = fingerprint
        text = _json(doc) if compact else json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False)
        (data_dir / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    verify_res = verify_built_site(out_root, forbidden_slugs=forbidden_slugs)
    if not verify_res["ok"]:
        raise RuntimeError("Site verification failed: " + "; ".join(verify_res["errors"]))

    return {
        "ok": True,
        "release": release,
        "priors_version": SOLVER_PRIORS_VERSION,
        "source_sha256": fingerprint,
        "active_models": [m["slug"] for m in active_models],
        "hybrid_receipts": len(receipts_payload["hybrid_receipts"]),
        "standalone_baselines": len(receipts_payload["standalone_baselines"]),
        "preset_reproduce_count": sum(1 for r in receipts_payload["hybrid_receipts"] if r.get("reproduce")),
        "verification": verify_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build static HybridAFD GitHub Pages site (measured-only receipts explorer).")
    ap.add_argument("--source-dir", default=str(REPO_ROOT), help="Source repository or staged public export directory.")
    ap.add_argument("--site-src", default=None, help="Static shell source directory (defaults to <source-dir>/site).")
    ap.add_argument("--out", default=str(REPO_ROOT / "_site"), help="Output build directory (default: _site).")
    ap.add_argument("--release", default=None, help="Release version filter (defaults to <source-dir>/VERSION).")
    ap.add_argument("--pretty", action="store_true", help="Pretty-print JSON files instead of compact JSON.")
    ap.add_argument("--json", action="store_true", help="Emit JSON build summary.")
    args = ap.parse_args(argv)

    res = build_pages_site(
        source_dir=Path(args.source_dir),
        site_src_dir=Path(args.site_src) if args.site_src else None,
        out_dir=Path(args.out),
        release=args.release,
        compact=not args.pretty,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        v = res["verification"]
        print(
            f"[pages] Built v{res['release']} -> {res['out_dir']} | "
            f"models={len(res['active_models'])} receipts={res['hybrid_receipts']}+{res['standalone_baselines']} "
            f"presets={res['preset_reproduce_count']} "
            f"data_gz={v.get('total_gzip_bytes', 0) / 1024:.1f} KiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
