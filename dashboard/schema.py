#!/usr/bin/env python3
"""Universal schema validation, placement expansion, IP sanitization, and
multi-system benchmark receipt normalization for HybridAFD Dashboard.

Pure Python 3.9+ stdlib, zero side effects on import.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from cli.receipt_evidence import loads as load_receipt  # noqa: E402
from cli.schemas import BENCH_RUN_SCHEMA, BENCHMARK_SCHEMA, TOPOLOGY_SCHEMA  # noqa: E402

GIB = float(1 << 30)

# Hardware reference catalog (GB/s memory bandwidth, default total GiB, default memory_type)
HARDWARE_FACTS: list[dict[str, Any]] = [
    {"needle": "M5 Ultra", "bw_gb_s": 1200.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "M5 Max", "bw_gb_s": 614.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "M4 Max", "bw_gb_s": 546.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "M4 Pro", "bw_gb_s": 273.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "M3 Ultra", "bw_gb_s": 800.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "M3 Max", "bw_gb_s": 400.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "M2 Ultra", "bw_gb_s": 800.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "M1 Ultra", "bw_gb_s": 800.0, "mem_type": "unified_metal", "kind": "metal"},
    {"needle": "GB10", "bw_gb_s": 273.0, "mem_type": "unified_cuda", "kind": "cuda", "default_mem_gib": 119.7},
    {"needle": "DGX Spark", "bw_gb_s": 273.0, "mem_type": "unified_cuda", "kind": "cuda", "default_mem_gib": 119.7},
    {"needle": "RTX PRO 6000", "bw_gb_s": 1792.0, "mem_type": "gddr7", "kind": "cuda", "default_mem_gib": 95.59},
    {"needle": "RTX 5090", "bw_gb_s": 1792.0, "mem_type": "gddr7", "kind": "cuda", "default_mem_gib": 32.0},
    {"needle": "RTX 4090", "bw_gb_s": 1008.0, "mem_type": "gddr6x", "kind": "cuda", "default_mem_gib": 24.0},
    {"needle": "H100", "bw_gb_s": 3350.0, "mem_type": "hbm3", "kind": "cuda", "default_mem_gib": 80.0},
    {"needle": "B200", "bw_gb_s": 8000.0, "mem_type": "hbm3e", "kind": "cuda", "default_mem_gib": 180.0},
]

_IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")

NODE_PALETTE = [
    "var(--node-0)",  # coordinator CUDA (lime-green)
    "var(--node-1)",  # worker 1 (violet)
    "var(--node-2)",  # worker 2 (cyan-teal)
    "var(--node-3)",  # worker 3 (amber)
    "var(--node-4)",  # worker 4 (rose)
]


def lookup_hardware_facts(device: str | None) -> dict[str, Any]:
    if not device:
        return {}
    low = device.lower()
    for row in HARDWARE_FACTS:
        if row["needle"].lower() in low:
            return dict(row)
    return {}


def chip_mem_bw_gb_s(device: str | None) -> float | None:
    facts = lookup_hardware_facts(device)
    return facts.get("bw_gb_s")


def short_device_name(device: str | None) -> str:
    if not device:
        return "Unknown"
    s = device
    for rem in (
        "NVIDIA ",
        "Apple ",
        " Blackwell",
        " Workstation Edition",
    ):
        s = s.replace(rem, "")
    return " ".join(s.split()).strip()


def sanitize_ips(obj: Any, ip_map: dict[str, str] | None = None) -> Any:
    """Replace every IPv4 literal in strings with <alias> or <ip>."""
    mapping = ip_map or {}

    def _repl(m: re.Match[str]) -> str:
        octets = [int(m.group(i)) for i in range(1, 5)]
        if any(o > 255 for o in octets):
            return m.group(0)
        ip = m.group(0)
        if ip in mapping:
            return f"<{mapping[ip]}>"
        return "<ip>"

    if isinstance(obj, str):
        return _IPV4_RE.sub(_repl, obj)
    if isinstance(obj, list):
        return [sanitize_ips(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_ips(v, mapping) for k, v in obj.items()}
    return obj


def _extract_ip(url_or_host: str | None) -> str | None:
    if not url_or_host or not isinstance(url_or_host, str):
        return None
    m = _IPV4_RE.search(url_or_host)
    if not m:
        return None
    if any(int(m.group(i)) > 255 for i in range(1, 5)):
        return None
    return m.group(0)


def _parse_gpu_count(val: Any) -> int:
    if val is None or isinstance(val, bool):
        return 1
    if isinstance(val, (int, float)):
        return max(1, int(val))
    m = re.match(r"^\s*(\d+)", str(val))
    return max(1, int(m.group(1))) if m else 1


def transport_label(transport: str | None, link_gbps: float | None = None) -> str:
    t = (transport or "tcp").strip().lower()
    if "tb5" in t or "thunderbolt5" in t or "thunderbolt_5" in t or "thunderbolt 5" in t:
        if "rdma" in t:
            return f"TB5 RDMA ({int(link_gbps)}G)" if link_gbps else "TB5 RDMA"
        return f"TB5 {int(link_gbps)}G" if link_gbps else "TB5"
    if "tb4" in t or "thunderbolt4" in t or "thunderbolt_4" in t or "thunderbolt 4" in t:
        return "Thunderbolt 4"
    if "pcie" in t:
        has_x16 = ("x16" in t) or ("_16" in t) or (t == "pcie_5_x16")
        if "5" in t and has_x16:
            return "PCIe 5.0 ×16"
        if "5" in t:
            return "PCIe 5.0"
        return "PCIe"
    if t == "roce_rdma" or "rdma" in t:
        return f"RoCEv2 RDMA ({int(link_gbps)} GbE)" if link_gbps else "RoCEv2 RDMA"
    if t == "tcp_200gbe" or (link_gbps and link_gbps >= 100 and "tcp" in t):
        return f"{int(link_gbps)} GbE TCP"
    if t in ("tcp_25gbe", "25gbe") or (link_gbps and 22.0 <= link_gbps <= 30.0 and "tcp" in t):
        return "25 GbE TCP"
    if t == "tcp_10gbe" or (link_gbps and 9.0 <= link_gbps < 20.0):
        return "10 GbE TCP"
    if t in ("tcp_2.5gbe", "tcp_2p5gbe") or (link_gbps and 2.0 <= link_gbps < 5.0):
        return "2.5 GbE TCP"
    if t == "udp":
        return f"{link_gbps:g} GbE UDP" if link_gbps else "UDP"
    if link_gbps:
        return f"{link_gbps:g} GbE {t.upper()}"
    return t.upper()


def _infer_node_form(node: dict[str, Any]) -> str:
    explicit = str(node.get("form") or "").strip().lower()
    if explicit:
        return explicit
    dev = f"{node.get('device') or ''} {node.get('label') or ''}".lower()
    if "spark" in dev or "gb10" in dev:
        return "spark"
    if "macbook" in dev or ("m4 pro" in dev) or ("m3 max" in dev and "studio" not in dev):
        return "macbook"
    if "studio" in dev or "ultra" in dev or node.get("kind") == "metal":
        return "studio"
    if "5090" in dev:
        return "gpu5090"
    return "gpu"


def _infer_link_medium(link: dict[str, Any]) -> str:
    explicit = str(link.get("medium") or "").strip().lower()
    if explicit in ("eth", "rdma", "pcie", "tb5", "tb4"):
        return explicit
    t = f"{link.get('transport') or ''} {link.get('label') or ''}".lower()
    if "tb4" in t or "thunderbolt4" in t or "thunderbolt_4" in t or "thunderbolt 4" in t:
        return "tb4"
    if "tb5" in t or "thunderbolt5" in t or "thunderbolt_5" in t or "thunderbolt 5" in t:
        return "tb5"
    if "pcie" in t:
        return "pcie"
    if "rdma" in t or "roce" in t or "connectx" in t:
        return "rdma"
    return "eth"


def _infer_link_scope(link: dict[str, Any], role_by_id: dict[str, str]) -> str:
    explicit = str(link.get("scope") or "").strip().lower()
    if explicit in ("intra", "afd", "peer"):
        return explicit
    r_from = role_by_id.get(str(link.get("from") or ""))
    r_to = role_by_id.get(str(link.get("to") or ""))
    if r_from == "coordinator" and r_to == "coordinator":
        return "intra"
    if r_from == "worker" and r_to == "worker":
        return "peer"
    return "afd"


def _kind_semantic_color(node: dict[str, Any], kind_rank: int) -> str:
    kind = str(node.get("kind") or "").lower()
    role = str(node.get("role") or "").lower()
    if kind == "metal":
        return "#7D77F2" if (kind_rank % 2 == 0) else "#C4B5FD"
    if kind == "cuda" and role == "worker":
        return "#31B6C8" if (kind_rank % 2 == 0) else "#D9902B"
    if kind == "cuda":
        return "#76A713"
    return NODE_PALETTE[kind_rank % len(NODE_PALETTE)]


def _build_coord_members(node: dict[str, Any]) -> list[dict[str, Any]]:
    gpus = _parse_gpu_count(node.get("gpus"))
    if gpus <= 1:
        return []
    dev = f"{node.get('device') or ''} {node.get('label') or ''}".lower()
    is_spark = "spark" in dev or "gb10" in dev
    prefix = "Spark" if is_spark else "GPU"
    tot = node.get("mem_total_gib")
    lim = node.get("mem_limit_gib")
    per_tot = round(float(tot) / gpus, 2) if tot is not None else None
    per_lim = round(float(lim) / gpus, 2) if lim is not None else None
    return [
        {
            "id": f"{node['id']}:{r}",
            "name": f"{prefix} {r}",
            "rank": r,
            "form": "spark" if is_spark else "gpu",
            "mem_total_gib": per_tot,
            "mem_limit_gib": per_lim,
            "head": r == 0,
        }
        for r in range(gpus)
    ]


def _synthesize_intra_link(coord_node: dict[str, Any]) -> dict[str, Any] | None:
    gpus = _parse_gpu_count(coord_node.get("gpus"))
    if gpus <= 1:
        return None
    dev = f"{coord_node.get('device') or ''} {coord_node.get('label') or ''}".lower()
    is_spark = "spark" in dev or "gb10" in dev
    if is_spark:
        return {
            "scope": "intra",
            "medium": "rdma",
            "transport": "roce_rdma",
            "link_gbps": 400.0,
            "label": "400G RoCEv2",
            "synthesized": True,
        }
    return {
        "scope": "intra",
        "medium": "pcie",
        "transport": "pcie_5_x16",
        "link_gbps": 64.0,
        "label": "PCIe 5.0 ×16",
        "synthesized": True,
    }


# =============================================================================
# Placement Spec Expansion (prefix, bitmask, ep3, hybrid, asym, explicit)
# =============================================================================
def expand_placement(
    placement: dict[str, Any] | None,
    *,
    layers: int,
    experts: int,
    nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ensure placement has a complete per-layer `layers[]` array, `policy`, `spec`, and `summary`."""
    p = copy.deepcopy(placement) if isinstance(placement, dict) else {}
    coord_ids = {n["id"] for n in nodes if n.get("role") == "coordinator"}
    if not coord_ids and nodes:
        coord_ids = {nodes[0]["id"]}
    coord_id = next((n["id"] for n in nodes if n["id"] in coord_ids), "coord")
    workers = [n["id"] for n in nodes if n["id"] not in coord_ids]
    cuda_workers = [n["id"] for n in nodes if n["id"] not in coord_ids and n.get("kind") == "cuda"]
    metal_workers = [n["id"] for n in nodes if n["id"] not in coord_ids and n.get("kind") == "metal"]
    primary_worker = metal_workers[0] if metal_workers else (workers[0] if workers else coord_id)
    secondary_cuda = cuda_workers[0] if cuda_workers else (workers[0] if workers else coord_id)

    n_layers = max(1, int(layers or 1))
    n_experts = max(1, int(experts or 1))

    # If explicit layers[] already provided and covers layers, normalize & summarize it.
    if isinstance(p.get("layers"), list) and len(p["layers"]) > 0:
        norm_layers = []
        for idx, item in enumerate(p["layers"]):
            if not isinstance(item, dict):
                continue
            li = int(item.get("layer", idx))
            exp_map = {str(k): int(v) for k, v in (item.get("experts") or {}).items() if int(v) > 0}
            if not exp_map:
                exp_map = {coord_id: n_experts}
            local_complete = all(k in coord_ids for k in exp_map)
            entry = {
                "layer": li,
                "attention_node": str(item.get("attention_node") or coord_id),
                "local_complete": bool(item.get("local_complete", local_complete)),
                "experts": exp_map,
            }
            if item.get("bits") is not None:
                entry["bits"] = item["bits"]
            if item.get("tag"):
                entry["tag"] = str(item["tag"])
            norm_layers.append(entry)
        norm_layers.sort(key=lambda x: x["layer"])
        p["layers"] = norm_layers
        if not p.get("policy"):
            p["policy"] = _infer_policy(norm_layers, coord_id)
        if not p.get("summary"):
            p["summary"] = _summarize_placement(norm_layers, nodes, coord_id)
        if not p.get("spec"):
            p["spec"] = p["policy"]
        return p

    spec = str(p.get("spec") or "").strip()
    policy = str(p.get("policy") or "").strip().lower()
    norm_layers: list[dict[str, Any]] = []

    # 1. Bitmask placement: mask:0x... or 3bit_first with mask
    mask_match = re.search(r"0x[0-9a-fA-F]+", spec)
    if mask_match or p.get("local_mask"):
        mask_str = str(p.get("local_mask") or (mask_match.group(0) if mask_match else "0x0"))
        mask_val = int(mask_str, 16) if mask_str.lower().startswith("0x") else int(mask_str)
        local_cnt = 0
        for i in range(n_layers):
            is_local = bool((mask_val >> i) & 1)
            if is_local:
                local_cnt += 1
            norm_layers.append({
                "layer": i,
                "attention_node": coord_id,
                "local_complete": is_local,
                "experts": {coord_id: n_experts} if is_local else {primary_worker: n_experts},
            })
        is_contiguous = all(norm_layers[i]["local_complete"] for i in range(local_cnt)) and all(
            not norm_layers[i]["local_complete"] for i in range(local_cnt, n_layers)
        )
        p["policy"] = "prefix" if is_contiguous and policy != "bitmask" else "bitmask"
        p["spec"] = spec or f"mask:{hex(mask_val)}"
        p["local_mask"] = hex(mask_val)
        p["local_layers"] = local_cnt
        p["layers"] = norm_layers
        p["summary"] = p.get("summary") or _summarize_placement(norm_layers, nodes, coord_id)
        return p

    # 2. Multi-node EP specs: asym:50:304,208:512,0,0 | hybrid:40:512,0,0 | ep3:176,176,160
    if spec.startswith("asym:"):
        # asym:<split_layer>:<cuda_worker_exp>,<coord_exp>:<mac_exp>,<s2_exp>,<s3_exp>
        parts = spec.split(":")
        split_k = int(parts[1]) if len(parts) > 1 else n_layers // 2
        lo = [int(x) for x in parts[2].split(",")] if len(parts) > 2 else [n_experts // 2, n_experts - n_experts // 2]
        hi = [int(x) for x in parts[3].split(",")] if len(parts) > 3 else [n_experts, 0, 0]
        for i in range(n_layers):
            if i < split_k:
                exp_map = {}
                if len(lo) >= 1 and lo[0] > 0:
                    exp_map[secondary_cuda] = lo[0]
                if len(lo) >= 2 and lo[1] > 0:
                    exp_map[coord_id] = lo[1]
            else:
                exp_map = {}
                if len(hi) >= 1 and hi[0] > 0:
                    exp_map[primary_worker] = hi[0]
                if len(hi) >= 2 and hi[1] > 0:
                    exp_map[secondary_cuda] = hi[1]
                if len(hi) >= 3 and hi[2] > 0:
                    exp_map[coord_id] = hi[2]
            norm_layers.append({
                "layer": i,
                "attention_node": coord_id,
                "local_complete": (len(exp_map) == 1 and coord_id in exp_map),
                "experts": exp_map,
            })
        p["policy"] = "ep"
        p["layers"] = norm_layers
        p["summary"] = p.get("summary") or _summarize_placement(norm_layers, nodes, coord_id)
        return p

    if spec.startswith("hybrid:"):
        # hybrid:<split_layer>:<mac_exp>,<s2_exp>,<s3_exp> (lower layers split evenly across CUDA pair)
        parts = spec.split(":")
        split_k = int(parts[1]) if len(parts) > 1 else n_layers // 2
        hi = [int(x) for x in parts[2].split(",")] if len(parts) > 2 else [n_experts, 0, 0]
        half = n_experts // 2
        for i in range(n_layers):
            if i < split_k:
                exp_map = {secondary_cuda: half, coord_id: n_experts - half} if secondary_cuda != coord_id else {coord_id: n_experts}
            else:
                exp_map = {}
                if len(hi) >= 1 and hi[0] > 0:
                    exp_map[primary_worker] = hi[0]
                if len(hi) >= 2 and hi[1] > 0:
                    exp_map[secondary_cuda] = hi[1]
                if len(hi) >= 3 and hi[2] > 0:
                    exp_map[coord_id] = hi[2]
            norm_layers.append({
                "layer": i,
                "attention_node": coord_id,
                "local_complete": (len(exp_map) == 1 and coord_id in exp_map),
                "experts": exp_map,
            })
        p["policy"] = "ep"
        p["layers"] = norm_layers
        p["summary"] = p.get("summary") or _summarize_placement(norm_layers, nodes, coord_id)
        return p

    if spec.startswith("ep3:") or spec.startswith("ep2:") or spec.startswith("ep:"):
        counts = [int(x) for x in spec.split(":", 1)[1].split(",") if x.strip().isdigit()]
        # Order in AFD3 ep3:176,176,160 is [mac, spark2, spark3] or match nodes order
        order = [primary_worker, secondary_cuda, coord_id] if len(counts) == 3 and len(nodes) >= 3 else [n["id"] for n in nodes]
        exp_map = {}
        for idx, cnt in enumerate(counts):
            if cnt > 0 and idx < len(order):
                exp_map[order[idx]] = exp_map.get(order[idx], 0) + cnt
        for i in range(n_layers):
            norm_layers.append({
                "layer": i,
                "attention_node": coord_id,
                "local_complete": (len(exp_map) == 1 and coord_id in exp_map),
                "experts": dict(exp_map),
            })
        p["policy"] = "ep"
        p["layers"] = norm_layers
        p["summary"] = p.get("summary") or _summarize_placement(norm_layers, nodes, coord_id)
        return p

    # 3. Default contiguous prefix:K
    k_match = re.search(r"(\d+)", spec)
    K = int(p.get("local_layers") if p.get("local_layers") is not None else (int(k_match.group(1)) if k_match else n_layers // 2))
    K = max(0, min(n_layers, K))
    for i in range(n_layers):
        is_local = i < K
        norm_layers.append({
            "layer": i,
            "attention_node": coord_id,
            "local_complete": is_local,
            "experts": {coord_id: n_experts} if is_local else {primary_worker: n_experts},
        })
    p["policy"] = policy or "prefix"
    p["spec"] = spec or f"prefix:{K}"
    p["local_layers"] = K
    p["layers"] = norm_layers
    p["summary"] = p.get("summary") or _summarize_placement(norm_layers, nodes, coord_id)
    return p


def _infer_policy(norm_layers: list[dict[str, Any]], coord_id: str) -> str:
    if any(len(x["experts"]) > 1 for x in norm_layers):
        return "ep"
    seen_remote = False
    for x in norm_layers:
        if x["local_complete"]:
            if seen_remote:
                return "bitmask"
        else:
            seen_remote = True
    return "prefix"


def _format_ranges(indices: list[int]) -> str:
    if not indices:
        return "none"
    ranges: list[str] = []
    start = prev = indices[0]
    for x in indices[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append(f"L{start}..{prev}" if start != prev else f"L{start}")
            start = prev = x
    ranges.append(f"L{start}..{prev}" if start != prev else f"L{start}")
    return ", ".join(ranges)


def _summarize_placement(norm_layers: list[dict[str, Any]], nodes: list[dict[str, Any]], coord_id: str) -> str:
    labels = {n["id"]: n.get("label") or n["id"] for n in nodes}
    groups: dict[tuple[tuple[str, int], ...], list[int]] = {}
    for item in norm_layers:
        sig = tuple(sorted((k, v) for k, v in item["experts"].items() if v > 0))
        groups.setdefault(sig, []).append(item["layer"])
    parts = []
    for sig, idxs in groups.items():
        rng = _format_ranges(idxs)
        if len(sig) == 1:
            nid, cnt = sig[0]
            parts.append(f"{rng} {labels.get(nid, nid)} ({cnt})")
        else:
            desc = " + ".join(f"{labels.get(nid, nid)}:{cnt}" for nid, cnt in sig)
            parts.append(f"{rng} EP[{desc}]")
    return " · ".join(parts)


# =============================================================================
# Topology Normalization & Live Schema Adapter (stats_schema = 1)
# =============================================================================
def normalize_topology(topo: dict[str, Any]) -> dict[str, Any]:
    """Ensure a topology dict conforms cleanly to hybridafd.topology.v1."""
    t = copy.deepcopy(topo) if isinstance(topo, dict) else {}
    t["schema"] = TOPOLOGY_SCHEMA

    m = dict(t.get("model") or {})
    m.setdefault("id", m.get("name") or "unknown-model")
    m.setdefault("name", str(m["id"]).split("/")[-1])
    m.setdefault("family", "moe")
    m.setdefault("quant", "unknown")
    m["layers"] = int(m.get("layers") or 40)
    m["hidden"] = int(m.get("hidden") or 4096)
    m["experts"] = int(m.get("experts") or 128)
    m["topk"] = int(m.get("topk") or 8)
    if m.get("wire_req_bytes") is None:
        m["wire_req_bytes"] = m["topk"] * 8 + m["hidden"] * 2
    if m.get("wire_resp_bytes") is None:
        m["wire_resp_bytes"] = m["hidden"] * 2
    if "drafter" not in m:
        m["drafter"] = None
    if not isinstance(m.get("features"), dict):
        m["features"] = {}
    t["model"] = m

    nodes = []
    kind_counts: dict[str, int] = {}
    for idx, raw_n in enumerate(t.get("nodes") or []):
        if not isinstance(raw_n, dict):
            continue
        n = dict(raw_n)
        n.setdefault("id", f"node{idx}")
        n.setdefault("label", n["id"])
        n.setdefault("role", "coordinator" if idx == 0 else "worker")
        facts = lookup_hardware_facts(n.get("device"))
        n.setdefault("kind", facts.get("kind", "cuda" if n["role"] == "coordinator" else "metal"))
        n.setdefault("device", n["label"])
        n.setdefault("memory_type", facts.get("mem_type", "gddr7" if n["kind"] == "cuda" else "unified_metal"))
        n["form"] = _infer_node_form(n)
        gpus = _parse_gpu_count(n.get("gpus"))
        if n.get("bw_gb_s") is None and facts.get("bw_gb_s") is not None:
            n["bw_gb_s"] = facts["bw_gb_s"]
        if n.get("mem_total_gib") is None and facts.get("default_mem_gib") is not None:
            n["mem_total_gib"] = round(float(facts["default_mem_gib"]) * gpus, 2)
        k_key = f"{n['role']}:{n['kind']}"
        k_rank = kind_counts.get(k_key, 0)
        kind_counts[k_key] = k_rank + 1
        n.setdefault("color", _kind_semantic_color(n, k_rank))
        if n["role"] == "coordinator" and gpus > 1:
            if not n.get("members"):
                n["members"] = _build_coord_members(n)
            if not n.get("intra_link"):
                syn = _synthesize_intra_link(n)
                if syn:
                    n["intra_link"] = syn
        nodes.append(n)
    t["nodes"] = nodes

    role_by_id = {str(n["id"]): str(n.get("role") or "worker") for n in nodes}
    links = []
    for raw_l in (t.get("links") or []):
        if not isinstance(raw_l, dict):
            continue
        lk = dict(raw_l)
        tr_raw = str(lk.get("transport") or "tcp")
        if tr_raw.lower() == "tcp_2p5gbe":
            tr_raw = "tcp_2.5gbe"
        lk["transport"] = tr_raw
        lk["medium"] = _infer_link_medium(lk)
        lk["scope"] = _infer_link_scope(lk, role_by_id)
        if not lk.get("label"):
            if lk["medium"] == "tb5" and lk.get("cables") and "rdma" in tr_raw.lower():
                lk["label"] = f"{int(lk['cables'])}× TB5 RDMA"
            else:
                lk["label"] = transport_label(lk.get("transport"), lk.get("link_gbps"))
        links.append(lk)
    t["links"] = links

    t["placement"] = expand_placement(
        t.get("placement"),
        layers=m["layers"],
        experts=m["experts"],
        nodes=nodes,
    )

    # Additive worker shard metadata derived across ALL layers (never invents expert_range)
    workers = [n for n in nodes if n.get("role") != "coordinator"]
    pl_layers = t["placement"].get("layers") or []
    if workers and pl_layers:
        for w_idx, wk in enumerate(workers):
            if wk.get("shard"):
                continue
            wid = str(wk["id"])
            own_objs = [
                layer for layer in pl_layers
                if isinstance(layer.get("experts"), dict) and int(layer["experts"].get(wid) or 0) > 0
            ]
            if not own_objs:
                continue
            own_layers = [int(layer["layer"]) for layer in own_objs]
            is_ep = any(
                len([nid for nid, cnt in (layer.get("experts") or {}).items() if int(cnt or 0) > 0]) > 1
                for layer in own_objs
            )
            is_contiguous = (own_layers[-1] - own_layers[0] + 1) == len(own_layers)
            counts = sorted({int((layer.get("experts") or {}).get(wid) or 0) for layer in own_objs})
            shard: dict[str, Any] = {
                "mode": "expert" if is_ep else ("layer" if len(workers) > 1 else "full"),
                "layer_count": len(own_layers),
                "contiguous": is_contiguous,
            }
            if is_contiguous:
                shard["layer_range"] = [own_layers[0], own_layers[-1]]
            if is_ep:
                shard["ep_rank"] = w_idx
                if len(counts) == 1:
                    shard["expert_count"] = counts[0]
                else:
                    shard["expert_count_min"] = counts[0]
                    shard["expert_count_max"] = counts[-1]
            wk["shard"] = shard

    return t


_CATALOG_MODELS_CACHE: list[dict[str, Any]] | None = None


def _load_catalog_models() -> list[dict[str, Any]]:
    global _CATALOG_MODELS_CACHE
    if _CATALOG_MODELS_CACHE is not None:
        return _CATALOG_MODELS_CACHE
    cat_path = Path(__file__).resolve().parent.parent / "models" / "catalog.json"
    try:
        raw = json.loads(cat_path.read_text(encoding="utf-8"))
        models = raw.get("models") if isinstance(raw, dict) else None
        _CATALOG_MODELS_CACHE = [m for m in (models or []) if isinstance(m, dict)]
    except Exception:
        _CATALOG_MODELS_CACHE = []
    return _CATALOG_MODELS_CACHE


def _infer_model_metadata(model_str: str, afd_stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """Infer model metadata from models/catalog.json and live counters when inline topology is omitted."""
    low = (model_str or "").lower()
    st = afd_stats or {}
    loc = st.get("local_layers")
    rem = st.get("remote_layers")
    total_layers = (int(loc) + int(rem)) if (loc is not None and rem is not None and (int(loc) + int(rem)) > 0) else None
    live_dspark_block = int(st["dspark_block"]) if isinstance(st.get("dspark_block"), (int, float)) and int(st["dspark_block"]) > 0 else None

    matched: dict[str, Any] | None = None
    models = _load_catalog_models()
    if low:
        for m in models:
            keys = [
                str(m.get("slug") or "").lower(),
                str(m.get("upstream_repo") or "").lower(),
                str(m.get("name") or "").lower(),
            ]
            if any(k and (k in low or low in k) for k in keys):
                matched = m
                break
            slug_toks = [t for t in re.split(r"[^a-z0-9]+", keys[0]) if len(t) >= 3]
            if slug_toks and all(t in low for t in slug_toks[:2]):
                matched = m
                break
    if matched is None and "engram_bytes" in st:
        matched = next((m for m in models if float(m.get("engram_gib") or 0) > 0), None)

    if matched is not None:
        slug = str(matched.get("slug") or "custom")
        layers = total_layers or int(matched.get("layers") or 40)
        dr = matched.get("drafter") if isinstance(matched.get("drafter"), dict) else None
        drafter_out = None
        if dr:
            dname = str(dr.get("name") or "Drafter")
            short_d = "DSpark" if "dspark" in dname.lower() else dname
            dblock = live_dspark_block or int(dr.get("block") or 7)
            drafter_out = {"name": short_d, "block": dblock, "tap_layers": [max(0, layers - 3), max(0, layers - 2), max(0, layers - 1)]}
        engram_gib = float(matched.get("engram_gib") or 0.0)
        features: dict[str, Any] = {}
        if engram_gib > 0:
            engram_live = round(float(st.get("engram_bytes", 0)) / GIB, 1) if "engram_bytes" in st else round(engram_gib, 1)
            features = {
                "engram_layers": [1, 14],
                "engram_gib": {"l1": round(engram_gib / 2.0, 1), "l14": round(engram_gib / 2.0, 1), "total": engram_live},
                "ced_boundary": int(matched.get("default_local_layers") or 20),
            }
        disp_name = str(matched.get("name") or slug).split(" (", 1)[0]
        if disp_name.endswith("-1017"):
            disp_name = disp_name[: -len("-1017")]
        is_ds41 = "deepseek" in slug or engram_gib > 0
        hidden = 5120 if is_ds41 else 4096
        experts = 384 if is_ds41 else 128
        topk = 6 if is_ds41 else 8
        return {
            "id": str(matched.get("upstream_repo") or slug),
            "name": disp_name,
            "family": "deepseek-v4" if is_ds41 else slug.split("-", 1)[0],
            "quant": str(matched.get("quant") or "unknown"),
            "params_total_b": 685.0 if is_ds41 else None,
            "params_active_b": 37.0 if is_ds41 else None,
            "layers": layers,
            "hidden": hidden,
            "experts": experts,
            "topk": topk,
            "wire_req_bytes": topk * 8 + hidden * 2,
            "wire_resp_bytes": hidden * 2,
            "drafter": drafter_out,
            "features": features,
        }

    # Unknown model without inline topology: derive purely from counters
    name = model_str or "HybridAFD Model"
    return {
        "id": name,
        "name": name,
        "family": "custom",
        "quant": "unknown",
        "params_total_b": None,
        "params_active_b": None,
        "layers": total_layers or 40,
        "hidden": 4096,
        "experts": 128,
        "topk": 8,
        "drafter": ({"name": "DSpark", "block": live_dspark_block} if live_dspark_block else None),
        "features": {},
    }


def _infer_cuda_device_name(per_gpu_gib: float) -> str:
    if 86.0 <= per_gpu_gib <= 104.0:
        return "NVIDIA RTX PRO 6000"
    if 112.0 <= per_gpu_gib <= 136.0:
        return "NVIDIA GB10"
    if 28.0 <= per_gpu_gib <= 36.0:
        return "NVIDIA RTX 5090"
    if 21.0 <= per_gpu_gib <= 26.0:
        return "NVIDIA RTX 4090"
    return "CUDA GPU"


def _infer_mac_total_gib(mac_lim: float, sim_256: bool) -> float:
    if sim_256:
        return max(256.0, mac_lim)
    if mac_lim > 220.0:
        return 512.0
    if mac_lim > 110.0:
        return 256.0
    if mac_lim > 80.0:
        return 128.0
    if mac_lim > 0.0:
        return 96.0
    return 128.0


def adapt_live_stats_to_topology(
    afd_stats: dict[str, Any] | None,
    health: dict[str, Any] | None,
    cluster_cfg: dict[str, Any] | None,
    node_probes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build canonical hybridafd.topology.v1 from live stats_schema=1 (/afd_stats) + optional config."""
    st = afd_stats if isinstance(afd_stats, dict) else {}
    hlth = health if isinstance(health, dict) else {}
    cfg = cluster_cfg if isinstance(cluster_cfg, dict) else {}
    probes = node_probes or {}

    # Native schema 3 topology embedded directly in /afd_stats!
    if isinstance(st.get("topology"), dict) and st["topology"].get("model") and st["topology"].get("nodes"):
        topo = copy.deepcopy(st["topology"])
        # Merge any live hardware probe data (e.g. mem_total_gib, device) without overwriting explicit fields
        for n in topo.get("nodes", []):
            pr = probes.get(n.get("id", ""))
            if pr and pr.get("device") and not n.get("device"):
                n["device"] = pr["device"]
            if pr and pr.get("mem_total_gib") and not n.get("mem_total_gib"):
                n["mem_total_gib"] = pr["mem_total_gib"]
        return normalize_topology(topo)

    # Inline schema 3 fields (model dict + nodes list directly on /afd_stats)
    if isinstance(st.get("model"), dict) and isinstance(st.get("nodes"), list):
        return normalize_topology({
            "model": st["model"],
            "nodes": st["nodes"],
            "links": st.get("links") or cfg.get("links") or [],
            "placement": st.get("placement") or {"spec": st.get("spec") or ""},
        })

    # Counter-only /afd_stats responses without inline topology
    cfg_topo = cfg.get("topology") if isinstance(cfg.get("topology"), dict) else {}
    model_hint = (
        (st.get("model") if isinstance(st.get("model"), str) else None)
        or (hlth.get("model") if isinstance(hlth.get("model"), str) else None)
        or ((cfg_topo.get("model") or {}).get("name") if isinstance(cfg_topo.get("model"), dict) else None)
        or ""
    )
    if isinstance(cfg_topo.get("model"), dict) and cfg_topo["model"].get("name") and not st.get("model"):
        model = copy.deepcopy(cfg_topo["model"])
    else:
        model = _infer_model_metadata(model_hint, st)

    # Build nodes from config if provided, otherwise synthesize from live stats/probes
    cfg_nodes = cfg.get("nodes") or cfg_topo.get("nodes") or []
    nodes: list[dict[str, Any]] = []
    if cfg_nodes:
        for cn in cfg_nodes:
            n = copy.deepcopy(cn)
            pr = probes.get(n.get("id", "")) or {}
            if pr.get("device"):
                n["device"] = pr["device"]
            if pr.get("mem_total_gib"):
                n["mem_total_gib"] = pr["mem_total_gib"]
            if pr.get("mem_limit_gib") and not n.get("mem_limit_gib"):
                n["mem_limit_gib"] = pr["mem_limit_gib"]
            if pr.get("gpus"):
                n["gpus"] = len(pr["gpus"])
            nodes.append(n)
    else:
        # Synthesize 2-node (or 3-node if spark2 present in st) from live stats
        raw_gpu_totals = st.get("gpu_vram_total_bytes") or []
        gpu_totals = [float(x) for x in raw_gpu_totals if float(x) > 0]
        gpu_cnt = len(gpu_totals) if gpu_totals else (len((probes.get("coordinator") or {}).get("gpus") or []) or 1)
        coord_mem = round(sum(gpu_totals) / GIB, 2) if gpu_totals else (
            round(float((hlth.get("memory") or {}).get("limit", 0)) / GIB, 1) or 96.0
        )
        per_gpu_gib = (coord_mem / max(1, gpu_cnt)) if gpu_totals else 0.0
        coord_dev = (
            st.get("gpu_name")
            or hlth.get("device")
            or (_infer_cuda_device_name(per_gpu_gib) if gpu_totals else "CUDA Coordinator")
        )
        coord_probe = probes.get("coordinator") or {}
        if coord_probe.get("device"):
            coord_dev = coord_probe["device"]
        if coord_probe.get("mem_total_gib"):
            coord_mem = coord_probe["mem_total_gib"]
        short_c = short_device_name(coord_dev)
        nodes.append({
            "id": "coordinator",
            "label": f"{gpu_cnt}× {short_c}" if gpu_cnt > 1 else short_c,
            "role": "coordinator",
            "kind": "cuda",
            "device": coord_dev,
            "mem_total_gib": coord_mem,
            "mem_limit_gib": round(max(1.0, coord_mem - 2.0 * gpu_cnt), 1),
            "gpus": gpu_cnt,
        })
        if isinstance(st.get("spark2"), dict):
            nodes.append({
                "id": "spark2",
                "label": "Spark 2",
                "role": "worker",
                "kind": "cuda",
                "device": "NVIDIA GB10",
                "mem_total_gib": 119.7,
                "mem_limit_gib": 112.0,
            })
        mac_probe = probes.get("worker_mac") or probes.get("mac") or {}
        mac_dev = mac_probe.get("device") or "Apple Silicon"
        mac_lim_raw = round(float(st.get("mac_metal_limit_bytes", 0)) / GIB, 1)
        mac_mem = mac_probe.get("mem_total_gib") or _infer_mac_total_gib(mac_lim_raw, bool(st.get("mac_simulate_256gb")))
        mac_lim = mac_lim_raw or mac_probe.get("mem_limit_gib") or round(mac_mem * 0.75, 1)
        if mac_lim > mac_mem:
            mac_mem = _infer_mac_total_gib(mac_lim, False)
        nodes.append({
            "id": "mac",
            "label": short_device_name(mac_dev) if mac_dev != "Apple Silicon" else "Mac Worker",
            "role": "worker",
            "kind": "metal",
            "device": mac_dev,
            "mem_total_gib": mac_mem,
            "mem_limit_gib": mac_lim,
        })

    # Links
    links = copy.deepcopy(cfg.get("links") or cfg_topo.get("links") or [])
    if not links and len(nodes) >= 2:
        coord_id = nodes[0]["id"]
        link_topo = str(st.get("link_topology") or "").lower()
        for w in nodes[1:]:
            if w.get("kind") == "cuda":
                links.append({"from": coord_id, "to": w["id"], "transport": "roce_rdma", "link_gbps": 200.0, "mtu": 4096})
            else:
                tr = "udp" if st.get("transport") == 1 else "tcp_10gbe"
                gbps = 10.0
                if "dual" in link_topo and "10g" in link_topo:
                    tr = "dual_10gbe"
                    gbps = 20.0
                elif "tb5" in link_topo and "rdma" in link_topo:
                    tr = "tb5_rdma"
                    gbps = 80.0
                elif "tb5" in link_topo:
                    tr = "tb5_tcp"
                    gbps = 80.0
                elif "2.5g" in link_topo or "2500" in link_topo:
                    tr = "tcp_2.5gbe"
                    gbps = 2.5
                c_probe = probes.get(coord_id) or {}
                spd = str((c_probe.get("nic") or {}).get("speed") or "")
                if not link_topo:
                    if "2500" in spd:
                        gbps = 2.5
                        tr = "tcp_2.5gbe"
                    elif "10000" in spd:
                        gbps = 10.0
                        tr = "tcp_10gbe"
                mtu = (c_probe.get("nic") or {}).get("mtu") or 1500
                links.append({"from": coord_id, "to": w["id"], "transport": tr, "link_gbps": gbps, "mtu": mtu})

    # Placement
    placement: dict[str, Any] = {}
    if st.get("spec"):
        placement["spec"] = str(st["spec"])
    elif st.get("local_mask"):
        placement["local_mask"] = str(st["local_mask"])
        placement["spec"] = f"mask:{st['local_mask']}"
        placement["policy"] = "bitmask"
    elif st.get("local_layers") is not None:
        placement["local_layers"] = int(st["local_layers"])
        placement["spec"] = f"prefix:{int(st['local_layers'])}"
        placement["policy"] = "prefix"
    elif cfg_topo.get("placement"):
        placement = copy.deepcopy(cfg_topo["placement"])

    return normalize_topology({
        "model": model,
        "nodes": nodes,
        "links": links,
        "placement": placement,
    })


# =============================================================================
# Contract B Validation: hybridafd.benchmark.v1
# =============================================================================
def validate_benchmark_receipt(obj: Any) -> list[str]:
    """Return a list of schema validation errors (empty list == valid)."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["Receipt root must be a JSON object"]
    if obj.get("schema") != BENCHMARK_SCHEMA:
        errs.append(f"schema must be {BENCHMARK_SCHEMA!r}, got {obj.get('schema')!r}")
    for req in ("id", "title", "rig", "topology", "config", "metrics"):
        if req not in obj or obj[req] is None:
            errs.append(f"Missing required top-level field: {req}")

    rig = obj.get("rig")
    if isinstance(rig, dict):
        for k in ("id", "name"):
            if not rig.get(k):
                errs.append(f"rig.{k} is required")
        if rig.get("simulated") is not None:
            errs.extend(validate_simulated_block(rig["simulated"], "rig.simulated"))
    elif rig is not None:
        errs.append("rig must be an object")

    topo = obj.get("topology")
    if isinstance(topo, dict):
        model = topo.get("model")
        if not isinstance(model, dict) or not model.get("name") or not model.get("layers"):
            errs.append("topology.model must include 'name' and positive 'layers'")
        nodes = topo.get("nodes")
        if not isinstance(nodes, list) or len(nodes) < 1:
            errs.append("topology.nodes must be a non-empty list")
        else:
            for idx, n in enumerate(nodes):
                if not isinstance(n, dict) or not n.get("id") or not n.get("role"):
                    errs.append(f"topology.nodes[{idx}] must include 'id' and 'role'")
                else:
                    if n.get("simulated") is not None:
                        errs.extend(validate_simulated_block(n["simulated"], f"topology.nodes[{idx}].simulated"))
                    errs.extend(validate_gpu_power_clock(n, f"topology.nodes[{idx}]"))
        if not isinstance(topo.get("placement"), dict):
            errs.append("topology.placement must be an object")
    elif topo is not None:
        errs.append("topology must be an object")

    metrics = obj.get("metrics")
    if not isinstance(metrics, dict):
        errs.append("metrics must be an object")
    else:
        rf = metrics.get("roofline")
        if rf is not None:
            errs.extend(validate_roofline_block(rf))
        pwr = metrics.get("power")
        if pwr is not None:
            if not isinstance(pwr, dict):
                errs.append("metrics.power must be an object")
            else:
                errs.extend(validate_gpu_power_clock(pwr, "metrics.power"))
        # Parity integrity: never allow parity.status == "exact" when any sub-check failed
        par = metrics.get("parity")
        if isinstance(par, dict) and str(par.get("status") or "").strip().lower() == "exact":
            if par.get("exact_vs_undrafted") is False or par.get("all_exact") is False:
                errs.append("metrics.parity.status cannot be 'exact' when exact_vs_undrafted or all_exact is false")
            c1 = metrics.get("c1")
            if isinstance(c1, dict) and c1.get("exact_vs_undrafted") is False:
                errs.append("metrics.parity.status cannot be 'exact' when metrics.c1.exact_vs_undrafted is false")
            for lidx, lc in enumerate(metrics.get("long_context") or []):
                if isinstance(lc, dict) and lc.get("exact_cold_warm_parity") is False:
                    lbl = lc.get("label") or f"index {lidx}"
                    errs.append(
                        f"metrics.parity.status cannot be 'exact' when long_context[{lbl}] has exact_cold_warm_parity=false"
                    )
        # Validate optional per_gpu_peak_gib on memory nodes
        mem = metrics.get("memory")
        if isinstance(mem, dict) and isinstance(mem.get("nodes"), list):
            for midx, mn in enumerate(mem["nodes"]):
                if not isinstance(mn, dict):
                    continue
                pg = mn.get("per_gpu_peak_gib")
                if pg is not None:
                    if not isinstance(pg, list) or not pg or not all(
                        isinstance(x, (int, float)) and not isinstance(x, bool) and float(x) >= 0.0 for x in pg
                    ):
                        errs.append(f"metrics.memory.nodes[{midx}].per_gpu_peak_gib must be a non-empty list of non-negative numbers")

    return errs


def validate_gpu_power_clock(obj: dict[str, Any], ctx: str = "node") -> list[str]:
    """Validate optional GPU SKU, power cap (W), and clock limit (MHz) metadata."""
    errs: list[str] = []
    if obj.get("gpu_sku") is not None:
        if not isinstance(obj["gpu_sku"], str) or not obj["gpu_sku"].strip():
            errs.append(f"{ctx}.gpu_sku must be a non-empty string")
    for k in ("power_limit_w", "power_default_w", "power_draw_w", "clock_limit_mhz", "clock_max_mhz", "clock_boost_mhz"):
        if k in obj and obj[k] is not None:
            v = obj[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0:
                errs.append(f"{ctx}.{k} must be a positive number (or null)")
    return errs


def validate_simulated_block(sim: Any, ctx: str = "simulated") -> list[str]:
    """Validate optional rig.simulated / topology.nodes[].simulated metadata."""
    errs: list[str] = []
    if not isinstance(sim, dict):
        return [f"{ctx} must be an object"]
    if not sim.get("target") or not isinstance(sim.get("target"), str):
        errs.append(f"{ctx}.target must be a non-empty string")
    if sim.get("badge") is not None and not isinstance(sim.get("badge"), str):
        errs.append(f"{ctx}.badge must be a string")
    if sim.get("host_device") is not None and not isinstance(sim.get("host_device"), str):
        errs.append(f"{ctx}.host_device must be a string")
    if sim.get("cap_gib") is not None:
        if not isinstance(sim.get("cap_gib"), (int, float)) or float(sim["cap_gib"]) <= 0:
            errs.append(f"{ctx}.cap_gib must be a positive number")
    if sim.get("notes") is not None and not isinstance(sim.get("notes"), str):
        errs.append(f"{ctx}.notes must be a string")
    return errs


def check_simulated_caps(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Check every node declaring simulated.cap_gib against measured peak_gib (or used_gib).

    Returns a list of cap violation dicts (empty list == all simulated nodes within hard cap).
    """
    violations: list[dict[str, Any]] = []
    topo = run.get("topology") or {}
    nodes = topo.get("nodes") or []
    mem_nodes = ((run.get("metrics") or {}).get("memory") or {}).get("nodes") or []
    mem_by_id = {str(m.get("node_id") or ""): m for m in mem_nodes if isinstance(m, dict)}

    for idx, n in enumerate(nodes):
        if not isinstance(n, dict):
            continue
        sim = n.get("simulated")
        if not isinstance(sim, dict) or sim.get("cap_gib") is None:
            continue
        cap = float(sim["cap_gib"])
        nid = str(n.get("id") or "")
        mn = mem_by_id.get(nid)
        if mn is None and idx < len(mem_nodes) and isinstance(mem_nodes[idx], dict):
            mn = mem_nodes[idx]
        if not isinstance(mn, dict):
            continue
        if mn.get("peak_gib") is not None:
            measured = float(mn["peak_gib"])
            field = "peak_gib"
        elif mn.get("used_gib") is not None:
            measured = float(mn["used_gib"])
            field = "used_gib"
        else:
            continue
        if measured > cap:
            violations.append({
                "node_id": nid or str(mn.get("node_id") or f"node{idx}"),
                "label": str(n.get("label") or mn.get("label") or nid or f"node{idx}"),
                "target": str(sim.get("target") or "simulated target"),
                "field": field,
                "measured_gib": round(measured, 2),
                "cap_gib": round(cap, 2),
                "overage_gib": round(measured - cap, 2),
            })
        gpus = int(n.get("gpus") or 1)
        pg = mn.get("per_gpu_peak_gib")
        if gpus > 1 and isinstance(pg, list) and pg:
            per_gpu_cap = float(sim.get("per_gpu_cap_gib") or (cap / float(gpus)))
            for gidx, gval in enumerate(pg):
                if isinstance(gval, (int, float)) and float(gval) > per_gpu_cap:
                    violations.append({
                        "node_id": nid or str(mn.get("node_id") or f"node{idx}"),
                        "label": f"{n.get('label') or nid or f'node{idx}'} GPU {gidx}",
                        "target": f"{sim.get('target') or 'simulated target'} (per-GPU)",
                        "field": f"per_gpu_peak_gib[{gidx}]",
                        "measured_gib": round(float(gval), 2),
                        "cap_gib": round(per_gpu_cap, 2),
                        "overage_gib": round(float(gval) - per_gpu_cap, 2),
                    })
    return violations


def validate_roofline_block(rf: Any) -> list[str]:
    """Validate optional Gate 5 metrics.roofline block."""
    errs: list[str] = []
    if not isinstance(rf, dict):
        return ["metrics.roofline must be an object"]
    status = rf.get("status")
    if status not in ("pass", "warn", "fail"):
        errs.append(f"metrics.roofline.status must be 'pass'|'warn'|'fail', got {status!r}")
    ef = rf.get("empirical_floors")
    if ef is not None:
        if not isinstance(ef, dict):
            errs.append("metrics.roofline.empirical_floors must be an object")
        else:
            bp = ef.get("batch_points")
            if bp is not None:
                if not isinstance(bp, list):
                    errs.append("metrics.roofline.empirical_floors.batch_points must be a list")
                else:
                    for idx, pt in enumerate(bp):
                        if not isinstance(pt, dict) or pt.get("batch") is None:
                            errs.append(f"roofline.empirical_floors.batch_points[{idx}] must include 'batch'")
            for str_field in ("model_id", "shape", "chip_slug", "kernel_entry", "source", "quant_family"):
                if ef.get(str_field) is not None and not isinstance(ef.get(str_field), str):
                    errs.append(f"metrics.roofline.empirical_floors.{str_field} must be a string")
    bpct = rf.get("buckets_pct")
    if bpct is not None:
        if not isinstance(bpct, dict):
            errs.append("metrics.roofline.buckets_pct must be an object")
        else:
            for k in ("physics", "parity_tax", "kernel_overhead", "host_wire_slack"):
                if k in bpct and bpct[k] is not None and not isinstance(bpct[k], (int, float)):
                    errs.append(f"metrics.roofline.buckets_pct.{k} must be numeric")
    patho = rf.get("pathologies")
    if patho is not None and not isinstance(patho, dict):
        errs.append("metrics.roofline.pathologies must be an object")
    waivers = rf.get("waivers")
    if waivers is not None:
        if not isinstance(waivers, list):
            errs.append("metrics.roofline.waivers must be a list")
        else:
            for idx, w in enumerate(waivers):
                if not isinstance(w, dict) or not w.get("check") or not w.get("reason"):
                    errs.append(f"metrics.roofline.waivers[{idx}] must include 'check' and 'reason'")
    return errs


# =============================================================================
# Receipt Normalizers (Canonical hybridafd.benchmark.v1 + bench_run.v1)
# =============================================================================
def _file_source_meta(path: Path, adapter: str, base_root: Path | None = None) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    rel = str(path.name)
    if base_root is not None:
        try:
            rel = str(path.relative_to(base_root))
        except ValueError:
            rel = str(path.parent.parent.name + "/" + path.parent.name + "/" + path.name)
    return {
        "file": path.name,
        "relative_path": rel,
        "adapter": adapter,
        "sha256_12": hashlib.sha256(raw_bytes).hexdigest()[:12],
        "mtime": round(path.stat().st_mtime, 1),
    }


def _finalize_v2_run(raw_run: dict[str, Any], path: Path, base_root: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    errs = validate_benchmark_receipt(raw_run)
    if errs:
        return None, f"Invalid {BENCHMARK_SCHEMA}: " + "; ".join(errs)
    out = sanitize_ips(copy.deepcopy(raw_run))
    out["topology"] = normalize_topology(out["topology"])
    c1 = out.setdefault("metrics", {}).setdefault("c1", {})
    prompts = c1.get("prompts") or {}
    if isinstance(prompts, dict) and prompts:
        vals = [float(v["decode_tok_s"]) for v in prompts.values() if isinstance(v, dict) and v.get("decode_tok_s") is not None]
        if vals and c1.get("pooled_tok_s") is None:
            c1["pooled_tok_s"] = round(sum(vals) / len(vals), 2)
        if c1.get("code_tok_s") is None:
            cv = [
                float(v["decode_tok_s"])
                for k, v in prompts.items()
                if isinstance(v, dict)
                and v.get("decode_tok_s") is not None
                and any(t in k.lower() for t in ("code", "quick", "zig", "py", "js", "rust", "sql"))
            ]
            c1["code_tok_s"] = round(max(cv), 2) if cv else c1.get("pooled_tok_s")
        if c1.get("math_tok_s") is None:
            mv = [
                float(v["decode_tok_s"])
                for k, v in prompts.items()
                if isinstance(v, dict)
                and v.get("decode_tok_s") is not None
                and any(t in k.lower() for t in ("math", "multiply", "equation"))
            ]
            if mv:
                c1["math_tok_s"] = round(max(mv), 2)
        if c1.get("code_ttft_s") is None:
            for v in prompts.values():
                if isinstance(v, dict) and v.get("ttft_s") is not None:
                    c1["code_ttft_s"] = round(float(v["ttft_s"]), 4)
                    break
    out.setdefault("tags", [])
    out["rig"].setdefault("node_count", len(out["topology"]["nodes"]))
    out["rig"].setdefault("short_name", out["rig"].get("name", ""))
    out["rig"].setdefault("interconnects", [link.get("label") or link.get("transport", "tcp") for link in out["topology"].get("links", [])])
    out["source"] = _file_source_meta(path, BENCHMARK_SCHEMA, base_root)
    return out, None


def _normalize_bench_run_v1(raw: dict[str, Any], path: Path, base_root: Path | None) -> tuple[list[dict[str, Any]], str | None]:
    """Normalize bench/run_bench.py (`hybridafd.bench_run.v1`) output into canonical v2."""
    c1_in = raw.get("c1") if isinstance(raw.get("c1"), dict) else {}
    conc_in = raw.get("concurrency") if isinstance(raw.get("concurrency"), list) else []
    pf_in = raw.get("prefill") if isinstance(raw.get("prefill"), list) else []
    if not c1_in and not conc_in and not pf_in:
        return [], "Empty hybridafd.bench_run.v1 receipt"

    afd = raw.get("afd_stats") if isinstance(raw.get("afd_stats"), dict) else {}
    model_str = str(raw.get("model") or "HybridAFD Model")
    topo = adapt_live_stats_to_topology(afd or None, {"model": model_str}, None)
    nodes = topo.get("nodes") or []
    rig_name = " + ".join(n.get("label", n.get("id", "")) for n in nodes) or "Measured Rig"
    pl = topo.get("placement") or {}
    loc = pl.get("local_layers")
    rem = pl.get("remote_layers")
    split_lbl = f"K={loc} ({loc}/{rem})" if (loc is not None and rem is not None) else (pl.get("spec") or "measured")

    prompts_map: dict[str, Any] = {}
    raw_prompts = c1_in.get("prompts")
    if isinstance(raw_prompts, dict):
        for pid, item in raw_prompts.items():
            if isinstance(item, dict):
                prompts_map[str(pid)] = {
                    "decode_tok_s": item.get("decode_tok_s"),
                    "ttft_s": item.get("ttft_s"),
                    "tokens": item.get("completion_tokens") if item.get("completion_tokens") is not None else item.get("tokens"),
                    "sha256": item.get("sha256"),
                }
    elif isinstance(raw_prompts, list):
        for item in raw_prompts:
            if isinstance(item, dict) and (item.get("id") or item.get("name")):
                pid = str(item.get("id") or item.get("name"))
                prompts_map[pid] = {
                    "decode_tok_s": item.get("decode_tok_s"),
                    "ttft_s": item.get("ttft_s"),
                    "tokens": item.get("completion_tokens") if item.get("completion_tokens") is not None else item.get("tokens"),
                    "sha256": item.get("sha256"),
                }
    c1_out: dict[str, Any] = {
        "pooled_tok_s": c1_in.get("pooled_tok_s"),
        "code_tok_s": c1_in.get("code_tok_s"),
        "math_tok_s": c1_in.get("math_tok_s"),
        "prose_tok_s": c1_in.get("prose_tok_s"),
        "prompts": prompts_map,
    }
    rw = ((raw.get("internal_checks") or {}).get("copy_rewrite")) if isinstance(raw.get("internal_checks"), dict) else None
    if isinstance(rw, dict) and rw.get("decode_tok_s") is not None:
        c1_out["rewrite"] = {
            "decode_tok_s": rw.get("decode_tok_s"),
            "ttft_s": rw.get("ttft_s"),
            "tokens": rw.get("completion_tokens"),
        }

    lc_out = []
    for pf in pf_in:
        if not isinstance(pf, dict):
            continue
        lc_out.append({
            "label": str(pf.get("label") or ""),
            "target_tokens": pf.get("prompt_tokens"),
            "cold_prefill_tok_s": pf.get("cold_prefill_tok_s"),
            "cold_ttft_s": pf.get("cold_ttft_s"),
            "warm_ttft_s": pf.get("warm_ttft_s"),
            "cold_decode_tok_s": pf.get("cold_decode_tok_s"),
            "warm_decode_tok_s": pf.get("warm_decode_tok_s"),
        })

    run = {
        "schema": BENCHMARK_SCHEMA,
        "id": re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-") or "local-bench",
        "title": f"{topo['model']['name']} · {rig_name}",
        "timestamp_utc": str(raw.get("timestamp_utc") or ""),
        "tags": ["local-bench"],
        "rig": {
            "id": re.sub(r"[^a-z0-9]+", "-", rig_name.lower()).strip("-") or "local-rig",
            "name": rig_name,
            "short_name": rig_name,
            "node_count": len(nodes),
            "interconnects": [link.get("label") or link.get("transport", "tcp") for link in topo.get("links", [])],
        },
        "config": {
            "split_policy": pl.get("policy") or "prefix",
            "split_label": split_lbl,
            "drafter_name": (topo["model"].get("drafter") or {}).get("name"),
        },
        "topology": topo,
        "metrics": {
            "c1": c1_out,
            "concurrency": conc_in,
            "long_context": lc_out,
            "parity": {"status": "measured", "summary": "run_bench.py"},
            "memory": {"nodes": []},
        },
    }
    fin, err = _finalize_v2_run(run, path, base_root)
    if fin is None:
        return [], err
    fin["source"]["adapter"] = "hybridafd.bench_run.v1"
    return [fin], None


def normalize_receipt_file(path: Path, base_root: Path | None = None) -> tuple[list[dict[str, Any]], str | None]:
    """Load and normalize canonical benchmark and bench_run.v1 receipts."""
    try:
        raw = load_receipt(path.read_text(encoding="utf-8"))
    except Exception as e:
        return [], f"Invalid JSON: {e}"
    if not isinstance(raw, dict):
        return [], "Not a JSON object"

    if raw.get("schema") == BENCHMARK_SCHEMA:
        fin, err = _finalize_v2_run(raw, path, base_root)
        return ([fin], None) if fin is not None else ([], err)

    if raw.get("schema") == BENCH_RUN_SCHEMA:
        return _normalize_bench_run_v1(raw, path, base_root)

    return [], "Not a recognized benchmark receipt"


def _completeness_rank(r: dict[str, Any]) -> float:
    """Deterministic score for selecting the primary anchor within a sibling group."""
    tags = set(r.get("tags") or [])
    mt = r.get("metrics") or {}
    c1 = mt.get("c1") or {}
    par = mt.get("parity") or {}
    score = 0.0
    if "champion" in tags:
        score += 200.0
    if "reference" in tags:
        score -= 60.0
    if c1.get("code_tok_s") is not None:
        score += 100.0 + float(c1["code_tok_s"]) * 0.25
    elif c1.get("pooled_tok_s") is not None:
        score += 80.0 + float(c1["pooled_tok_s"]) * 0.2
    if isinstance(c1.get("rewrite"), dict) and c1["rewrite"].get("decode_tok_s") is not None:
        score += 30.0
    if mt.get("concurrency"):
        score += 60.0 + min(20.0, len(mt["concurrency"]) * 3.0)
    if mt.get("b32"):
        score += 15.0
    if mt.get("long_context"):
        score += 60.0 + min(20.0, len(mt["long_context"]) * 3.0)
    if (mt.get("memory") or {}).get("nodes"):
        score += 40.0
    if mt.get("breakdown"):
        score += 20.0
    if mt.get("roofline"):
        score += 30.0
    p_st = str(par.get("status") or "").lower()
    if p_st == "exact":
        score += 45.0
    elif p_st == "verified":
        score += 20.0
    return score


def _normalize_context_dict_to_long_context(run: dict[str, Any]) -> None:
    """Convert metrics.context {'8k': ..., '32k': ..., '131k': ...} into canonical metrics.long_context[] if absent."""
    mt = run.get("metrics")
    if not isinstance(mt, dict) or mt.get("long_context"):
        return
    ctx = mt.get("context")
    if not isinstance(ctx, dict) or not ctx:
        return
    rows: list[dict[str, Any]] = []
    for k, v in ctx.items():
        if not isinstance(v, dict):
            continue
        m = re.match(r"^\s*(\d+)\s*[kK]\s*$", str(k))
        if m:
            num_k = int(m.group(1))
            tgt = 131072 if num_k in (128, 131) else num_k * 1024
            lbl = f"{num_k}K"
        else:
            tgt = int(v.get("target_tokens") or v.get("prompt_tokens") or 0)
            lbl = str(k).upper()
        if tgt <= 0:
            continue
        row = dict(v)
        row.setdefault("target_tokens", tgt)
        row.setdefault("label", lbl)
        rows.append(row)
    if rows:
        rows.sort(key=lambda x: int(x.get("target_tokens") or 0))
        mt["long_context"] = rows


def _mac_studio_twin_rig_key(run: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Return (canonical_rig_key, mac_node_or_none) for coalescing sim-256G + real-512G Mac Studio runs.

    Runs that simulate the GPU (e.g. rig.simulated for sim-5090) are NEVER coalesced with real GPU rigs.
    """
    rig = run.get("rig") or {}
    base_key = str(rig.get("id") or rig.get("short_name") or "")
    if rig.get("simulated"):
        return base_key, None
    # Keep distinct feature-variant receipts (e.g. DSpark-7 v2, Async-NVMe Engram) as standalone cards
    if any(tok in base_key.lower() for tok in ("dspark7", "nvme-engram", "nvme_engram")):
        return base_key, None
    nodes = (run.get("topology") or {}).get("nodes") or []
    # Never coalesce GPU-simulated runs (even when simulated metadata lives only on the CUDA node).
    if any(
        isinstance(n, dict)
        and str(n.get("kind") or "").lower() != "metal"
        and bool(n.get("simulated"))
        for n in nodes
    ):
        return base_key, None
    mac_nodes = [
        n for n in nodes if isinstance(n, dict) and str(n.get("kind") or "").lower() == "metal"
    ]
    # Twin-tier 256/512 GB Mac Studio coalescing applies strictly to single-Mac topologies;
    # multi-Mac (EP=2 / TP=2 over TB5 RDMA) rigs must stay distinct with rank labels intact.
    if len(mac_nodes) != 1:
        return base_key, None
    mac_node = mac_nodes[0]
    mac_txt = " ".join(
        str(mac_node.get(k) or "") for k in ("device", "label")
    ).lower()
    if not ("m5 ultra" in mac_txt or "mac studio" in mac_txt):
        return base_key, None
    # Do not coalesce 96 GB M5 Ultra (<= 78 GiB cap) into the 256 / 512 GB twin-tier card
    mac_total = float(mac_node.get("mem_total_gib") or 0.0)
    sim = mac_node.get("simulated") if isinstance(mac_node.get("simulated"), dict) else None
    sim_cap = float(sim["cap_gib"]) if (sim and sim.get("cap_gib")) else None
    if (mac_total > 0.0 and mac_total < 200.0) or (sim_cap is not None and sim_cap < 150.0):
        return base_key, None
    # Verify Mac memory fits within 256 GB Studio cap (<= 215 GiB)
    cap_256 = sim_cap if sim_cap is not None else (
        float(mac_node["mem_limit_gib"])
        if mac_node.get("mem_limit_gib") and 150.0 <= float(mac_node["mem_limit_gib"]) <= 220.0
        else 215.0
    )
    mem_nodes = ((run.get("metrics") or {}).get("memory") or {}).get("nodes") or []
    mac_mem = next(
        (m for m in mem_nodes if isinstance(m, dict) and (m.get("kind") == "metal" or str(m.get("node_id") or "") == str(mac_node.get("id") or ""))),
        None,
    )
    if mac_mem and (mac_mem.get("peak_gib") or mac_mem.get("used_gib")):
        peak = float(mac_mem.get("peak_gib") if mac_mem.get("peak_gib") is not None else mac_mem["used_gib"])
        if peak > cap_256 + 0.05:
            return base_key, None
    # Canonicalize only the Mac capacity suffix (mac-studio-256 / sim-256gb-m5-ultra / 256g-m5-ultra / 512g-m5-ultra)
    coord_part = base_key.split("+", 1)[0] if "+" in base_key else base_key
    return f"{coord_part}+mac-studio-ultra", mac_node


def _apply_mac_studio_twin_tier(run: dict[str, Any]) -> None:
    """Annotate eligible 256/512 GB M5 Ultra Mac Studio runs with Option B twin-tier capacity metadata."""
    canon_key, mac_node = _mac_studio_twin_rig_key(run)
    if mac_node is None or not canon_key.endswith("+mac-studio-ultra"):
        return

    sim = mac_node.get("simulated") if isinstance(mac_node.get("simulated"), dict) else None
    raw_cap = float(sim["cap_gib"]) if (sim and sim.get("cap_gib")) else (
        float(mac_node["mem_limit_gib"])
        if mac_node.get("mem_limit_gib") and 150.0 <= float(mac_node["mem_limit_gib"]) <= 220.0
        else 215.0
    )
    cap_256 = round(raw_cap, 1)
    cap_512 = 440.0
    tiers = [
        {"label": "256G", "cap_gib": cap_256, "total_gib": 256.0},
        {"label": "512G", "cap_gib": cap_512, "total_gib": 512.0},
    ]

    # Attach twin-tier capacity metadata on Mac memory node & topology node
    mac_node["capacity_tiers"] = copy.deepcopy(tiers)
    mac_node["label"] = "Mac Studio"
    mac_node["device"] = "Apple M5 Ultra (256 / 512 GB)"
    if sim and "m5 ultra" in str(sim.get("host_device") or "").lower():
        # Identical 1.2 TB/s M5 Ultra silicon fitting cleanly inside 256 GB cap: clear redundant SIM badge
        mac_node.pop("simulated", None)

    mem_nodes = ((run.get("metrics") or {}).get("memory") or {}).get("nodes") or []
    for mn in mem_nodes:
        if isinstance(mn, dict) and (mn.get("kind") == "metal" or str(mn.get("node_id") or "") == str(mac_node.get("id") or "")):
            mn["label"] = "Mac Studio"
            mn["capacity_tiers"] = copy.deepcopy(tiers)

    # Clean unified rig title & short_name (no redundant sim-256 GB M5 truncation)
    rig = run.setdefault("rig", {})
    nodes = (run.get("topology") or {}).get("nodes") or []
    coord = next((n for n in nodes if isinstance(n, dict) and n.get("role") == "coordinator"), None)
    coord_dev = str((coord or {}).get("device") or "")
    coord_lbl = str((coord or {}).get("label") or "")
    gpus = int((coord or {}).get("gpus") or 1)
    if "rtx pro 6000" in (coord_dev + " " + coord_lbl).lower():
        prefix_full = f"{gpus}× RTX PRO 6000 Max-Q" if gpus > 1 else "RTX PRO 6000 Max-Q"
        prefix_short = f"{gpus}× RTX 6000 Max-Q" if gpus > 1 else "RTX 6000 Max-Q"
    elif "spark" in (coord_dev + " " + coord_lbl).lower() or "gb10" in coord_dev.lower():
        prefix_full = f"{gpus}× DGX Spark GB10" if gpus > 1 else "DGX Spark GB10"
        prefix_short = f"{gpus}× DGX Spark" if gpus > 1 else "DGX Spark"
    else:
        prefix_full = short_device_name(coord_dev) if coord_dev else coord_lbl
        prefix_short = prefix_full
    if prefix_full:
        rig["name"] = f"{prefix_full} + Mac Studio (256 / 512 GB)"
        rig["short_name"] = f"{prefix_short} + Studio 256/512G"
        rig["id"] = canon_key


def _gpu_power_clock_key(run: dict[str, Any]) -> str:
    """Return 'stock' or a canonical power/clock cap key so power-capped runs stay distinct."""
    nodes = (run.get("topology") or {}).get("nodes") or []
    coord = next((n for n in nodes if isinstance(n, dict) and n.get("role") == "coordinator"), None)
    if not coord:
        coord = nodes[0] if nodes and isinstance(nodes[0], dict) else {}
    pwr_lim = coord.get("power_limit_w")
    pwr_def = coord.get("power_default_w")
    clk_lim = coord.get("clock_limit_mhz")
    clk_max = coord.get("clock_max_mhz")
    parts: list[str] = []
    if pwr_lim is not None and pwr_def is not None and float(pwr_lim) < float(pwr_def) - 0.5:
        parts.append(f"{int(round(float(pwr_lim)))}w")
    if clk_lim is not None and (clk_max is None or float(clk_lim) < float(clk_max) - 1.0):
        parts.append(f"{int(round(float(clk_lim)))}mhz")
    return "-".join(parts) if parts else "stock"


def coalesce_sibling_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically coalesce complementary sibling receipts sharing exact
    (model.id, canonical_rig_key, placement.spec, drafter_enabled, power_clock_key).

    Combines sim-256 GB and real-512 GB M5 Ultra Mac Studio receipts for identical recipes
    into one unified 256 / 512 GB Mac Studio twin-tier run (Option B), while never mixing
    incompatible splits (e.g. K=9 32GB sim vs K=16/K=24, or GPU-simulated sim-5090 vs real GPU)
    or distinct GPU power/clock profiles (e.g. 250W vs stock 300W).
    """
    groups: dict[tuple[str, str, str, bool, str], list[dict[str, Any]]] = {}
    for raw_r in runs:
        r = copy.deepcopy(raw_r)
        _normalize_context_dict_to_long_context(r)
        topo = r.get("topology") or {}
        model = topo.get("model") or {}
        pl = topo.get("placement") or {}
        cfg = r.get("config") or {}
        canon_rig, _ = _mac_studio_twin_rig_key(r)
        key = (
            str(model.get("id") or model.get("name") or ""),
            canon_rig,
            str(pl.get("spec") or cfg.get("split_label") or ""),
            bool(cfg.get("drafter_enabled")),
            _gpu_power_clock_key(r),
        )
        groups.setdefault(key, []).append(r)

    coalesced: list[dict[str, Any]] = []
    for grp in groups.values():
        ordered = sorted(grp, key=lambda x: (-_completeness_rank(x), str(x.get("id") or "")))
        anchor = copy.deepcopy(ordered[0])
        if len(ordered) == 1:
            _apply_mac_studio_twin_tier(anchor)
            coalesced.append(anchor)
            continue

        # Only merge siblings from the same engine version family (e.g. don't merge DS4.1 v1 into v2!)
        anchor_tags = set(anchor.get("tags") or [])
        anchor_ver = "v2" if "v2" in anchor_tags else ("v1" if "v1" in anchor_tags else ("opt_v3" if "opt_v3" in anchor_tags else None))

        mt = anchor.setdefault("metrics", {})
        c1 = mt.setdefault("c1", {})
        conc_by_c: dict[int, dict[str, Any]] = {}
        for row in (mt.get("concurrency") or []):
            if isinstance(row, dict) and row.get("concurrency"):
                conc_by_c[int(row["concurrency"])] = copy.deepcopy(row)
        lc_by_t: dict[int, dict[str, Any]] = {}
        for row in (mt.get("long_context") or []):
            if isinstance(row, dict) and row.get("target_tokens"):
                lc_by_t[int(row["target_tokens"])] = copy.deepcopy(row)

        merged_files: list[str] = []
        a_file = (anchor.get("source") or {}).get("file")
        if a_file:
            merged_files.append(str(a_file))

        for sib in ordered[1:]:
            sib_tags = set(sib.get("tags") or [])
            sib_ver = "v2" if "v2" in sib_tags else ("v1" if "v1" in sib_tags else ("opt_v3" if "opt_v3" in sib_tags else None))
            if anchor_ver is not None and sib_ver is not None and anchor_ver != sib_ver:
                continue
            # Also skip older non-RDMA siblings if anchor is RDMA
            if ("rdma" in anchor_tags) and ("rdma" not in sib_tags) and ("conc-sibling" not in sib_tags) and ((sib.get("metrics") or {}).get("c1", {}).get("code_tok_s") is not None):
                continue

            smt = sib.get("metrics") or {}
            used_sib = False

            # Merge concurrency points (union by C; higher agg_tok_s wins on duplicate C)
            for row in (smt.get("concurrency") or []):
                if not isinstance(row, dict) or not row.get("concurrency") or row.get("agg_tok_s") is None:
                    continue
                cnum = int(row["concurrency"])
                prev = conc_by_c.get(cnum)
                if prev is None or float(row["agg_tok_s"]) > float(prev.get("agg_tok_s") or 0):
                    conc_by_c[cnum] = copy.deepcopy(row)
                    used_sib = True

            # Merge long_context points (union by target_tokens; preserve richer cold/warm fields)
            for row in (smt.get("long_context") or []):
                if not isinstance(row, dict) or not row.get("target_tokens"):
                    continue
                tgt = int(row["target_tokens"])
                if tgt not in lc_by_t:
                    lc_by_t[tgt] = copy.deepcopy(row)
                    used_sib = True

            # Fill missing b32 or upgrade if higher agg_tok_s
            sb32 = smt.get("b32")
            if isinstance(sb32, dict) and sb32.get("agg_tok_s") is not None:
                ab32 = mt.get("b32")
                if not isinstance(ab32, dict) or ab32.get("agg_tok_s") is None or float(sb32["agg_tok_s"]) > float(ab32["agg_tok_s"]):
                    mt["b32"] = copy.deepcopy(sb32)
                    used_sib = True

            # Fill missing c1 scalar metrics without overwriting anchor's primary C=1 suite
            sc1 = smt.get("c1") or {}
            for field in ("code_tok_s", "math_tok_s", "prose_tok_s", "pooled_tok_s", "code_ttft_s", "rewrite"):
                if c1.get(field) is None and sc1.get(field) is not None:
                    c1[field] = copy.deepcopy(sc1[field])
                    used_sib = True
            if not c1.get("prompts") and sc1.get("prompts"):
                c1["prompts"] = copy.deepcopy(sc1["prompts"])
                used_sib = True

            # Fill missing memory / breakdown / roofline
            smem = smt.get("memory") or {}
            amem = mt.setdefault("memory", {})
            if not amem.get("nodes") and smem.get("nodes"):
                amem["nodes"] = copy.deepcopy(smem["nodes"])
                used_sib = True
            if amem.get("swap_mb") is None and smem.get("swap_mb") is not None:
                amem["swap_mb"] = smem["swap_mb"]
                used_sib = True
            if mt.get("breakdown") is None and smt.get("breakdown") is not None:
                mt["breakdown"] = copy.deepcopy(smt["breakdown"])
                used_sib = True
            if mt.get("roofline") is None and smt.get("roofline") is not None:
                mt["roofline"] = copy.deepcopy(smt["roofline"])
                used_sib = True

            # Preserve richer model.features (e.g. ced_boundary, engram_layers)
            s_feats = ((sib.get("topology") or {}).get("model") or {}).get("features") or {}
            a_feats = anchor.setdefault("topology", {}).setdefault("model", {}).setdefault("features", {})
            for fk, fv in s_feats.items():
                if fk not in a_feats and fv is not None:
                    a_feats[fk] = copy.deepcopy(fv)
                    used_sib = True

            # Upgrade parity status to exact if sibling in exact same split proved exactness
            spar = smt.get("parity") or {}
            apar = mt.setdefault("parity", {})
            if apar.get("status") != "exact" and spar.get("status") == "exact":
                mt["parity"] = copy.deepcopy(spar)
                used_sib = True

            # Preserve / merge optional metrics.fidelity (Stage 1 KL + Stage 2 accuracy)
            sfid = smt.get("fidelity")
            if isinstance(sfid, dict) and sfid:
                afid = mt.get("fidelity")
                if not isinstance(afid, dict) or not afid:
                    mt["fidelity"] = copy.deepcopy(sfid)
                    used_sib = True
                else:
                    for fkey, fval in sfid.items():
                        if fval is None:
                            continue
                        if fkey not in afid or afid.get(fkey) is None:
                            afid[fkey] = copy.deepcopy(fval)
                            used_sib = True
                        elif (
                            fkey == "stage2"
                            and isinstance(afid.get("stage2"), dict)
                            and isinstance(fval, dict)
                        ):
                            for s2k, s2v in fval.items():
                                if s2k == "benchmarks":
                                    continue
                                if s2k not in afid["stage2"] or afid["stage2"].get(s2k) is None:
                                    afid["stage2"][s2k] = copy.deepcopy(s2v)
                                    used_sib = True
                            sb = fval.get("benchmarks")
                            if isinstance(sb, dict):
                                ab = afid["stage2"].setdefault("benchmarks", {})
                                if isinstance(ab, dict):
                                    for bname, brow in sb.items():
                                        if bname not in ab and brow is not None:
                                            ab[bname] = copy.deepcopy(brow)
                                            used_sib = True
                        elif (
                            fkey == "kl"
                            and isinstance(afid.get("kl"), dict)
                            and isinstance(fval, dict)
                        ):
                            for klk, klv in fval.items():
                                if klk not in afid["kl"] or afid["kl"].get(klk) is None:
                                    afid["kl"][klk] = copy.deepcopy(klv)
                                    used_sib = True

            if used_sib:
                sf = (sib.get("source") or {}).get("file")
                if sf and str(sf) not in merged_files:
                    merged_files.append(str(sf))

        mt["concurrency"] = [conc_by_c[k] for k in sorted(conc_by_c)]
        mt["long_context"] = [lc_by_t[k] for k in sorted(lc_by_t)]
        if len(merged_files) > 1:
            anchor.setdefault("source", {})["coalesced_sources"] = merged_files
        _apply_mac_studio_twin_tier(anchor)
        coalesced.append(anchor)

    return coalesced


def enrich_runs_and_pairs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cross-link Drafter ON/OFF pairs and verify exact SHA-256 parity across matching model/split runs."""
    # Group by (model.name, rig.id, config.split_label)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in runs:
        key = (
            str(((r.get("topology") or {}).get("model") or {}).get("name") or ""),
            str((r.get("rig") or {}).get("id") or ""),
            str((r.get("config") or {}).get("split_label") or ""),
        )
        groups.setdefault(key, []).append(r)

    pairs: list[dict[str, Any]] = []
    for (m_name, rig_id, split_lbl), grp in groups.items():
        on_runs = [r for r in grp if (r.get("config") or {}).get("drafter_enabled") and (r["metrics"].get("c1") or {}).get("prompts")]
        off_runs = [r for r in grp if not (r.get("config") or {}).get("drafter_enabled") and (r["metrics"].get("c1") or {}).get("prompts")]
        if not on_runs or not off_runs:
            continue
        # Pick best (highest code_tok_s) drafted run and undrafted run in this bucket
        best_on = max(on_runs, key=lambda r: float((r["metrics"].get("c1") or {}).get("code_tok_s") or 0.0))
        best_off = max(off_runs, key=lambda r: float((r["metrics"].get("c1") or {}).get("code_tok_s") or 0.0))
        sha_on = (best_on["metrics"].get("parity") or {}).get("sha256_map") or {}
        sha_off = (best_off["metrics"].get("parity") or {}).get("sha256_map") or {}
        shared = sorted(set(sha_on) & set(sha_off))
        matched = sum(1 for k in shared if sha_on[k] == sha_off[k])
        exact = bool(shared and matched == len(shared))
        if shared:
            for r in (best_on, best_off):
                p = r["metrics"].setdefault("parity", {})
                if p.get("status") != "exact":
                    p["status"] = "exact" if exact else "partial"
                    p["matched"] = f"{matched}/{len(shared)}"
                    p["summary"] = f"{matched}/{len(shared)} SHA-256 exact (drafter ON vs OFF)"
        on_tps = (best_on["metrics"].get("c1") or {}).get("code_tok_s")
        off_tps = (best_off["metrics"].get("c1") or {}).get("code_tok_s")
        speedup = round(on_tps / off_tps, 2) if (on_tps and off_tps and off_tps > 0) else None
        pairs.append({
            "model": m_name,
            "rig_id": rig_id,
            "split_label": split_lbl,
            "drafter_name": (best_on.get("config") or {}).get("drafter_name"),
            "drafted_id": best_on["id"],
            "undrafted_id": best_off["id"],
            "drafted_code_tok_s": on_tps,
            "undrafted_code_tok_s": off_tps,
            "speedup_x": speedup,
            "sha_matched": f"{matched}/{len(shared)}" if shared else None,
            "sha_exact": exact if shared else None,
        })
    return pairs
