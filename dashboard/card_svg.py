#!/usr/bin/env python3
"""Pure-Python stdlib HybridAFD Benchmark Summary Card SVG generator (1200x675).

Visual architecture (B1 Refined · Direction D+V1 Blueprint + Hardware-Semantic Color Contract):
- Hardware-first header: clean HybridAFD mark (left), single-line non-redundant metadata pills
  (Power/Clock, SIM disclosure, Date) on top-right, bold model headline + quant/drafter + quiet
  spec line, and bold silicon-colored hardware sub-headline with lighter-weight network links.
- Pure Dashboard magenta token ramp (#883467 -> #B83B88 -> #DB43A3 -> #FF6FB9 -> #F69DCD)
  for decode KPIs, C=1 workload bars, and concurrency scaling curves.
- Cyan (#5FD7E6) for Cold Prefill KPI, 2nd CUDA worker, RoCEv2, and TB5 RDMA interconnects.
- Silicon colors: lime (#76A713 / #B4F04E) coordinator CUDA, violet (#7D77F2 / #AAA5FF)
  Metal worker 0, lavender (#C4B5FD / #DDD6FE) Metal worker 1, orange (#E58F4A) Ethernet TCP.
- 50/50 split middle band (left C=1 Workloads bars, right Concurrency area/line chart;
  capability-gated fallback to Long-Context chart or full-width bars when <2 concurrency points).
- 50/50 Direction D+V1 Blueprint band:
  - Left: Mini Direction D + V1 layer-split rail (prefix, bitmask, EP, TP=2, asym-tp2, Engram).
  - Right: Explicit Cluster Fabric Graph (local-only, 2-node, 3-node chain, 3-node dual-NIC
    triangle with right-edge V1 TB5 RDMA mirror bracket, heterogeneous star, multi-coordinator).
- Inline per-node memory ceiling gauges (standard or Stacked Twin-Tier 256G/512G) + SWAP +
  Verification Seal (with Gate 5 roofline & SIM-cap enforcement).
- 100% Python 3.9+ stdlib, zero external deps (<5 ms/card), IPv4 sanitized.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

DASH_ROOT = Path(__file__).resolve().parent
if str(DASH_ROOT) not in sys.path:
    sys.path.insert(0, str(DASH_ROOT))

import schema as schema_mod  # noqa: E402

CARD_W = 1200
CARD_H = 675
REPO_URL = "github.com/swbiggart/HybridAFD"
HANDLE = "@woolsey"

FONT_FIG = "'DIN Alternate','Bahnschrift','Roboto Condensed','Arial Narrow',system-ui,-apple-system,sans-serif"
FONT_LAB = "'DIN Condensed','DIN Alternate','Bahnschrift','Arial Narrow',system-ui,-apple-system,sans-serif"
FONT_UI = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
FONT_MONO = "ui-monospace,'SF Mono',SFMono-Regular,Menlo,Consolas,monospace"

# Dashboard surface & ink palette
C_PLANE = "#08090B"
C_PANEL = "#121316"
C_SCREEN = "#07080A"
C_RAISED = "#191B1F"
C_LINE = "rgba(255,255,255,0.095)"
C_LINE2 = "rgba(255,255,255,0.20)"
C_GRID = "rgba(255,255,255,0.06)"
C_INK1 = "#E8ECEF"
C_INK2 = "#A7AFB9"
C_INK3 = "#7D8590"
C_INK4 = "#4A515A"

# Hardware-Semantic Color Contract
# 1) Tokens / Decode: pure Dashboard magenta ramp
C_MAG_1 = "#883467"
C_MAG_2 = "#B83B88"
C_MAG_3 = "#DB43A3"
C_MAG_4 = "#FF6FB9"
C_MAG_5 = "#F69DCD"

# 2) Prefill, RDMA / TB5 RDMA, & 2nd CUDA worker: cyan
C_CYAN = "#5FD7E6"
C_CYAN_FILL = "#31B6C8"

# 3) Silicon & Interconnects (aligned with HybridAFD Dashboard palette)
C_GREEN = "#76A713"
C_GREEN_T = "#B4F04E"
C_VIOLET = "#7D77F2"
C_VIOLET_T = "#AAA5FF"
C_VIOLET_2 = "#C4B5FD"
C_VIOLET_2_T = "#DDD6FE"
C_WIRE_T = "#E58F4A"
C_WARN = "#F2C230"
C_FAULT = "#FF5D5A"


def _esc(val: Any) -> str:
    return xml_escape(str(val if val is not None else ""), {'"': "&quot;", "'": "&#39;"})


def _trunc(text: str, max_chars: int) -> str:
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    return s[: max(1, max_chars - 1)].rstrip() + "…"


def _fmt(v: float | int | None, dec: int = 1) -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "—"
    if dec == 0:
        return f"{round(fv):,}"
    return f"{fv:,.{dec}f}"


def _approx_px(text: str, font_size: float, ratio: float = 0.59) -> float:
    return len(text) * font_size * ratio


def _nice_axis_max(val: float, steps: int = 3) -> float:
    if val <= 0:
        return float(steps * 10)
    raw = val / steps
    p = 10.0 ** math.floor(math.log10(raw))
    for k in (1.0, 1.5, 2.0, 2.5, 5.0, 10.0):
        if k * p >= raw:
            return k * p * steps
    return 10.0 * p * steps


def card_slug(run: dict[str, Any]) -> str:
    raw = str(run.get("id") or run.get("title") or "run").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    return slug or "run"


def model_rig_slug(run: dict[str, Any]) -> str:
    m = str(((run.get("topology") or {}).get("model") or {}).get("name") or "model")
    rig = str((run.get("rig") or {}).get("short_name") or (run.get("rig") or {}).get("id") or "rig")
    raw = f"{m}-{rig}".lower()
    slug = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    return slug or card_slug(run)


def _date_label(ts: str | None) -> str:
    if not ts:
        return ""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(ts))
    return m.group(1) if m else ""


def _pick_peak_conc(metrics: dict[str, Any]) -> dict[str, Any] | None:
    conc = metrics.get("concurrency") or []
    best = None
    for row in conc:
        if isinstance(row, dict) and row.get("agg_tok_s") is not None:
            if best is None or float(row["agg_tok_s"]) > float(best["agg_tok_s"]):
                best = dict(row)
                best["is_b32"] = False
    return best


def _pick_lc_sorted(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    lc = [x for x in (metrics.get("long_context") or []) if isinstance(x, dict)]
    if not lc and isinstance(metrics.get("context"), dict):
        for k, v in metrics["context"].items():
            if not isinstance(v, dict):
                continue
            item = dict(v)
            item.setdefault("label", str(k).upper())
            if not item.get("target_tokens"):
                m = re.match(r"^(\d+)[kK]$", str(k).strip())
                if m:
                    item["target_tokens"] = int(m.group(1)) * 1024
            lc.append(item)
    lc.sort(key=lambda x: int(x.get("target_tokens") or x.get("prompt_tokens") or 0))
    return lc


def _pill_svg(
    x: float,
    y: float,
    text: str,
    *,
    fg: str = C_INK2,
    border: str = C_LINE2,
    bg: str = C_RAISED,
    font_size: float = 10.5,
    font_family: str = FONT_MONO,
    pad_x: float = 8.5,
    height: float = 21.0,
    align_right: bool = False,
) -> tuple[str, float]:
    w = max(38.0, _approx_px(text, font_size, 0.60) + pad_x * 2)
    rx = (x - w) if align_right else x
    ty = y + height * 0.68
    svg = (
        f'<rect x="{rx:.1f}" y="{y:.1f}" width="{w:.1f}" height="{height:.1f}" rx="3" '
        f'fill="{bg}" stroke="{border}" stroke-width="1"/>'
        f'<text x="{rx + w / 2:.1f}" y="{ty:.1f}" text-anchor="middle" fill="{fg}" '
        f'font-family="{font_family}" font-size="{font_size:.1f}" font-weight="700">{_esc(text)}</text>'
    )
    return svg, w


def _node_silicon_colors(nodes: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Map node_id -> (fill_hex, bright_hex) honoring Direction D + V1 hardware-semantic colors:
    coordinator CUDA = lime, CUDA worker = cyan/amber, Metal worker 0 = violet, Metal worker 1 = lavender.
    """
    out: dict[str, tuple[str, str]] = {}
    cuda_worker_seen = 0
    metal_seen = 0
    for idx, n in enumerate(nodes):
        nid = str(n.get("id") or f"node{idx}")
        kind = str(n.get("kind") or "cuda").lower()
        role = str(n.get("role") or ("coordinator" if idx == 0 else "worker")).lower()
        if role == "coordinator":
            out[nid] = (C_GREEN, C_GREEN_T)
        elif kind == "metal":
            if metal_seen % 2 == 0:
                out[nid] = (C_VIOLET, C_VIOLET_T)
            else:
                out[nid] = (C_VIOLET_2, C_VIOLET_2_T)
            metal_seen += 1
        else:
            if cuda_worker_seen % 2 == 0:
                out[nid] = (C_CYAN_FILL, C_CYAN)
            else:
                out[nid] = ("#D9902B", C_WIRE_T)
            cuda_worker_seen += 1
    return out


def _strip_rank_and_gpu_parens(s: str) -> str:
    """Remove parenthetical rank/slice/GPU-index/layer-range suffixes cleanly."""
    out = re.sub(r"\s*\((?:EP|TP)?\s*Rank\s*\d+.*", "", s, flags=re.IGNORECASE)
    out = re.sub(r"\s*\(GPU\s*\d+\)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*\((?:RoCEv2\s*)?TP=\d+\)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*\([^)]*(?:L\d+\.\.\d+|\d+\s*Experts|Routed MoE|\d+(?:\.\d+)?\s*(?:GiB|GB|G)\s*cap)[^)]*\)", "", out, flags=re.IGNORECASE)
    return out.strip()


def _short_node_label(raw_label: str) -> str:
    """Rank-preserving compact node label so 2-Mac Rank 0 / Rank 1 never collide."""
    s = str(raw_label or "Node")
    rank_m = re.search(r"(?:EP|TP)?\s*Rank\s*(\d+)", s, re.IGNORECASE)
    rank_sfx = f" R{rank_m.group(1)}" if rank_m else ""
    sim_m5u = re.search(r"sim[- ](\d+)\s*GB\s*M5\s*Ultra", s, re.IGNORECASE)
    if sim_m5u:
        gb = sim_m5u.group(1)
        return f"sim-{gb}G{rank_sfx}" if rank_sfx else f"M5U sim-{gb}"
    if "512 GB M5 Ultra" in s or "M5 Ultra (512 GB)" in s:
        return f"M5U{rank_sfx}" if rank_sfx else "512G M5U"
    if "M5 Ultra (sim 256 GB)" in s:
        return f"sim-256G{rank_sfx}" if rank_sfx else "M5U sim-256"
    if "DGX Spark" in s:
        if "2×" in s or "2x" in s.lower():
            return "2× DGX Spark"
        return _trunc(s.replace("NVIDIA ", ""), 18)
    s = _strip_rank_and_gpu_parens(s)
    s = s.replace("Mac Studio (256 GB)", "Mac Studio")
    s = s.replace("Mac Studio (128 GB tier)", "Mac 128G")
    s = s.replace("128 GB M5 Max", "128G M5 Max")
    s = s.replace("M5 Max (128 GB)", "M5 Max")
    s = s.replace("M4 Pro (48 GB)", "M4 Pro")
    s = s.replace("48 GB Apple M4 Pro", "48G M4 Pro")
    s = s.replace("1× DGX Spark GB10", "DGX Spark")
    s = s.replace("sim-1× RTX 5090", "SIM RTX 5090")
    s = s.replace("2× RTX PRO 6000 Max-Q", "2× 6000 MQ")
    s = s.replace("RTX PRO 6000 Max-Q", "6000 MQ")
    s = s.replace("2× RTX PRO 6000", "2× RTX 6000")
    s = s.replace("RTX PRO 6000", "RTX 6000")
    s = s.replace("Spark 3 (32 GB sim)", "32G Sim")
    if rank_sfx and not s.endswith(rank_sfx):
        return _trunc(s, max(4, 18 - len(rank_sfx))) + rank_sfx
    return _trunc(s, 20)


def _short_link_token(lk: dict[str, Any] | None) -> str:
    """Ultra-compact speed/medium token for graph header tags (never produces 'RoCEv2G')."""
    if not lk:
        return "AFD"
    med = lk.get("medium") or "eth"
    gbps = float(lk.get("gbps") or 0)
    cables = lk.get("cables")
    if med == "tb5_tcp":
        return "TB5 TCP"
    if med == "tb5":
        return f"{int(cables)}×TB5" if cables else (f"TB5 {int(round(gbps))}G" if gbps else "TB5")
    if med == "tb4":
        return "TB4"
    if med == "rdma":
        return f"{int(round(gbps))}G RoCE" if gbps else "RoCEv2"
    if med == "pcie":
        return "PCIe"
    if gbps > 0:
        return f"{gbps:g}G"
    return str(lk.get("short") or "TCP")[:8]


def _readable_graph_label(raw_label: str) -> str:
    """Clearer hardware node label inside Cluster Fabric Graph boxes."""
    s = str(raw_label or "Node")
    rank_m = re.search(r"(?:EP|TP)?\s*Rank\s*(\d+)", s, re.IGNORECASE)
    rs = f" R{rank_m.group(1)}" if rank_m else ""
    sim_m5u = re.search(r"sim[- ](\d+)\s*GB\s*M5\s*Ultra", s, re.IGNORECASE)
    if sim_m5u:
        gb = sim_m5u.group(1)
        return f"sim-{gb}G M5U{rs}" if rs else f"M5 Ultra sim-{gb}"
    if "M5 Ultra" in s:
        sim_cap = re.search(r"sim[- ](\d+)\s*GB", s, re.IGNORECASE)
        if sim_cap:
            gb = sim_cap.group(1)
            return f"sim-{gb}G M5U{rs}" if rs else f"M5 Ultra sim-{gb}"
    if "512 GB M5 Ultra" in s or "M5 Ultra (512 GB)" in s:
        return f"M5 Ultra{rs}" if rs else "512G M5 Ultra"
    if "RTX PRO 6000 Max-Q" in s:
        return "2× RTX 6000 Max-Q" if ("2×" in s or "2x" in s.lower()) else "RTX 6000 Max-Q"
    if "RTX PRO 6000" in s:
        return "2× RTX 6000" if ("2×" in s or "2x" in s.lower()) else "RTX 6000"
    if "DGX Spark" in s:
        return "2× DGX Spark GB10" if ("2×" in s or "2x" in s.lower()) else "DGX Spark GB10"
    cleaned = _strip_rank_and_gpu_parens(s).replace("NVIDIA ", "").replace("Apple ", "").strip()
    return _trunc(cleaned, max(6, 22 - len(rs))) + rs


def _format_gpu_power_clock_badge(
    nodes: list[dict[str, Any]],
    rig: dict[str, Any],
    metrics: dict[str, Any],
) -> tuple[str, bool] | None:
    """Build crisp GPU SKU/power/clock badge text and capped flag from CUDA node or metrics.power.

    Returns (label_text, is_capped) or None when no power/clock metadata is present.
    """
    cuda_nodes = [n for n in nodes if isinstance(n, dict) and str(n.get("kind") or "").lower() == "cuda"]
    cuda_nodes.sort(key=lambda n: 0 if str(n.get("role") or "").lower() == "coordinator" else 1)

    src: dict[str, Any] | None = None
    for n in cuda_nodes:
        if any(n.get(k) is not None for k in ("power_limit_w", "clock_limit_mhz")):
            src = n
            break
    if src is None and isinstance(metrics.get("power"), dict):
        pwr = metrics["power"]
        if any(pwr.get(k) is not None for k in ("power_limit_w", "clock_limit_mhz")):
            src = pwr
    if src is None:
        return None

    sku_texts = [
        str(src.get("gpu_sku") or ""),
        str(src.get("device") or ""),
        str((src.get("simulated") or {}).get("host_device") or "") if isinstance(src.get("simulated"), dict) else "",
        str((rig.get("simulated") or {}).get("host_device") or "") if isinstance(rig.get("simulated"), dict) else "",
        str(rig.get("name") or ""),
    ]
    is_max_q = any("max-q" in t.lower() for t in sku_texts)

    plim = src.get("power_limit_w")
    pdef = src.get("power_default_w")
    clim = src.get("clock_limit_mhz")
    cmax = src.get("clock_max_mhz")

    power_capped = (
        plim is not None
        and pdef is not None
        and float(plim) < float(pdef) - 0.5
    )
    clock_capped = (
        clim is not None
        and (cmax is None or float(clim) < float(cmax) - 1.0)
    )
    is_capped = power_capped or clock_capped

    bits: list[str] = []
    if is_max_q:
        bits.append("Max-Q")
    if plim is not None:
        pf = float(plim)
        bits.append(f"{int(round(pf))}W" if abs(pf - round(pf)) < 0.05 else f"{pf:g}W")
    if clim is not None:
        bits.append(f"{int(round(float(clim)))} MHz")
    if not bits:
        return None
    return " · ".join(bits), is_capped


def _classify_link(
    lk: dict[str, Any],
    coord_ids: set[str],
    worker_ids: set[str],
) -> dict[str, Any]:
    """Classify a topology link accurately — never mislabeling TB5 RDMA as RoCEv2."""
    tr = str(lk.get("transport") or "").lower()
    frm = str(lk.get("from") or "")
    to = str(lk.get("to") or "")
    gbps = lk.get("link_gbps")
    cables = lk.get("cables")
    rtt = lk.get("rtt_us") if lk.get("rtt_us") is not None else lk.get("rtt_10kib_us")
    scope = str(lk.get("scope") or "").lower()
    if scope not in ("intra", "afd", "peer"):
        if frm in coord_ids and to in coord_ids:
            scope = "intra"
        elif frm in worker_ids and to in worker_ids:
            scope = "peer"
        else:
            scope = "afd"

    is_tb5 = "tb5" in tr or "thunderbolt5" in tr or "thunderbolt_5" in tr or "thunderbolt 5" in tr
    is_tb4 = "tb4" in tr or "thunderbolt4" in tr or "thunderbolt_4" in tr or "thunderbolt 4" in tr
    is_pcie = "pcie" in tr
    is_roce = (not is_tb5) and ("roce" in tr or "rdma" in tr)

    if is_tb5 and ("tcp" in tr) and ("rdma" not in tr):
        medium = "tb5_tcp"
        short = "TB5 Plain TCP"
        detail_parts = []
        if gbps:
            detail_parts.append(f"{int(round(float(gbps)))}G")
        if rtt is not None:
            detail_parts.append(f"{float(rtt):g} µs")
        detail = " · ".join(detail_parts) or "TCP (zero rdma_ctl)"
        color = C_WIRE_T
    elif is_tb5:
        medium = "tb5"
        if cables:
            short = f"{int(cables)}× TB5 RDMA"
        elif gbps:
            short = f"TB5 RDMA {int(round(float(gbps)))}G"
        else:
            short = "TB5 RDMA"
        detail_parts = []
        if gbps:
            detail_parts.append(f"{int(round(float(gbps)))}G")
        if rtt is not None:
            detail_parts.append(f"{float(rtt):g} µs")
        detail = " · ".join(detail_parts)
        color = C_CYAN
    elif is_roce:
        medium = "rdma"
        if rtt is not None:
            short = f"RoCEv2 {float(rtt):g} µs"
            detail = f"{int(round(float(gbps)))}G RDMA" if gbps else "RDMA"
        elif gbps:
            short = f"{int(round(float(gbps)))}G RoCEv2"
            detail = "RDMA"
        else:
            short = "RoCEv2 RDMA"
            detail = ""
        color = C_CYAN
    elif is_pcie:
        medium = "pcie"
        short = str(lk.get("label") or "PCIe 5.0 ×16")
        detail = f"{int(round(float(gbps)))} GB/s" if gbps else ""
        color = C_GREEN_T
    elif is_tb4:
        medium = "tb4"
        short = "Thunderbolt 4"
        detail = f"{int(round(float(gbps)))}G" if gbps else ""
        color = C_WIRE_T
    else:
        medium = "eth"
        g_str = f"{float(gbps):g} GbE" if gbps else "TCP"
        short = f"{g_str} TCP" if ("tcp" in tr or gbps) else g_str
        detail = f"{float(rtt):g} µs" if rtt is not None else (f"MTU {lk['mtu']}" if lk.get("mtu") else "")
        color = C_WIRE_T

    return {
        "from": frm,
        "to": to,
        "scope": scope,
        "medium": medium,
        "short": short,
        "detail": detail,
        "color": color,
        "gbps": float(gbps) if gbps else 0.0,
        "cables": cables,
        "rtt": rtt,
        "label": str(lk.get("label") or short),
        "synthesized": bool(lk.get("synthesized")),
    }


def _analyze_topology(clean_run: dict[str, Any]) -> dict[str, Any]:
    topo = clean_run.get("topology") or {}
    nodes = [n for n in (topo.get("nodes") or []) if isinstance(n, dict)]
    links = [lk for lk in (topo.get("links") or []) if isinstance(lk, dict)]
    rig = clean_run.get("rig") or {}
    cfg = clean_run.get("config") or {}
    pl = topo.get("placement") or {}

    coords = [n for idx, n in enumerate(nodes) if str(n.get("role") or ("coordinator" if idx == 0 else "worker")).lower() == "coordinator"]
    if not coords and nodes:
        coords = nodes[:1]
    coord_ids = {str(n.get("id") or f"node{idx}") for idx, n in enumerate(nodes) if n in coords}
    workers = [n for idx, n in enumerate(nodes) if n not in coords]
    worker_ids = {str(n.get("id") or f"node{idx}") for idx, n in enumerate(nodes) if n in workers}

    classified = [_classify_link(lk, coord_ids, worker_ids) for lk in links]
    afd_links = [l for l in classified if l["scope"] == "afd"]
    peer_links = [l for l in classified if l["scope"] == "peer"]
    intra_links = [l for l in classified if l["scope"] == "intra"]

    coord0 = coords[0] if coords else {}
    gpus_attr = schema_mod._parse_gpu_count(coord0.get("gpus")) if coord0 else 1
    total_coord_devs = len(coords) if len(coords) > 1 else gpus_attr

    intra_badge = None
    if intra_links:
        intra_badge = intra_links[0]
    elif isinstance(coord0.get("intra_link"), dict):
        intra_badge = _classify_link(coord0["intra_link"], coord_ids, worker_ids)
    elif total_coord_devs > 1:
        dev_lo = f"{coord0.get('device', '')} {coord0.get('label', '')}".lower()
        if "spark" in dev_lo or "gb10" in dev_lo:
            intra_badge = {"short": "400G RoCEv2", "medium": "rdma", "color": C_CYAN, "detail": f"TP={total_coord_devs}", "synthesized": True}
        else:
            intra_badge = {"short": "PCIe 5.0 ×16", "medium": "pcie", "color": C_GREEN_T, "detail": f"TP={total_coord_devs}", "synthesized": True}

    # Topology shape detection
    afd_targets = {l["to"] if l["from"] in coord_ids else l["from"] for l in afd_links}
    distinct_afd_media = {l["medium"] for l in afd_links}
    is_dual_striped = len(workers) == 2 and len(afd_targets) >= 2 and len(peer_links) >= 1 and len(distinct_afd_media) == 1
    is_chain_2mac = len(workers) == 2 and len(afd_targets) == 1 and len(peer_links) >= 1
    is_hetero_star = len(workers) >= 2 and not is_dual_striped and not is_chain_2mac

    # Concise AFD link summary (only label Ethernet TCP dual-links as "Striped")
    if is_dual_striped:
        gbps0 = afd_links[0]["gbps"]
        med0 = afd_links[0]["medium"]
        all_same = all(abs(l["gbps"] - gbps0) < 0.1 for l in afd_links)
        if all_same and gbps0 and med0 == "eth":
            afd_summary = f"{len(afd_links)}× {gbps0:g} GbE Striped"
        elif all_same:
            afd_summary = f"{len(afd_links)}× {afd_links[0]['short']}"
        else:
            afd_summary = " + ".join(l["short"] for l in afd_links[:2])
        afd_color = afd_links[0]["color"]
    elif is_hetero_star and afd_links:
        uniq_shorts = list(dict.fromkeys(l["short"] for l in afd_links))
        if len(uniq_shorts) == 1 and len(afd_links) > 1:
            afd_summary = f"{len(afd_links)}× {uniq_shorts[0]}"
        else:
            afd_summary = " + ".join(uniq_shorts[:2]) + ("…" if len(uniq_shorts) > 2 else "")
        afd_color = C_CYAN if any(l["medium"] in ("rdma", "tb5") for l in afd_links) else C_WIRE_T
    elif afd_links:
        afd_summary = afd_links[0]["short"]
        afd_color = afd_links[0]["color"]
    else:
        afd_summary = ""
        afd_color = C_INK3

    peer_summary = peer_links[0]["short"] if peer_links else None
    peer_detail = peer_links[0]["detail"] if peer_links else None
    peer_color = peer_links[0]["color"] if peer_links else C_CYAN

    # Count node-level simulated devices ONLY (never double-count rig.simulated + node.simulated!)
    sim_counts: dict[str, int] = {}
    sim_order: list[str] = []
    sim_raw_badge: dict[str, str] = {}

    def _sim_key(raw_s: str) -> str:
        return re.sub(r"\s+", " ", raw_s.lower().replace("sim ", "").replace("nvidia ", "").replace("apple ", "")).strip()

    for n in nodes:
        nsim = n.get("simulated")
        if not isinstance(nsim, dict):
            continue
        tgt = str(nsim.get("target") or "").strip()
        nb = str(nsim.get("badge") or (f"SIM {tgt}" if tgt else "")).strip()
        if not nb:
            continue
        k = _sim_key(tgt or nb)
        matched = next((prev for prev in sim_order if k == prev or k in prev or prev in k), None)
        if matched is not None:
            sim_counts[matched] += 1
            if len(nb) > len(sim_raw_badge[matched]):
                sim_raw_badge[matched] = nb
        else:
            sim_order.append(k)
            sim_counts[k] = 1
            sim_raw_badge[k] = nb

    rig_sim = rig.get("simulated")
    if isinstance(rig_sim, dict):
        rtgt = str(rig_sim.get("target") or "").strip()
        rb = str(rig_sim.get("badge") or (f"SIM {rtgt}" if rtgt else "")).strip()
        if rb:
            rk = _sim_key(rtgt or rb)
            rb_k = _sim_key(rb)
            matched = next(
                (prev for prev in sim_order if rk == prev or prev in rk or rk in prev or rb_k == _sim_key(sim_raw_badge[prev])),
                None,
            )
            if matched is not None:
                # Prefer explicit rig badge text when count == 1, WITHOUT incrementing count
                if sim_counts[matched] == 1 and len(rb) >= len(sim_raw_badge[matched]):
                    sim_raw_badge[matched] = rb
            else:
                sim_order.append(rk)
                sim_counts[rk] = 1
                sim_raw_badge[rk] = rb

    sim_pills: list[str] = []
    for k in sim_order:
        cnt = sim_counts[k]
        raw_b = sim_raw_badge[k]
        if cnt > 1:
            short_t = raw_b.replace("SIM ", "").replace("M5 Ultra", "M5U").replace(" GB", "G").strip()
            sim_pills.append(f"SIM {cnt}×{short_t}")
        else:
            sim_pills.append(raw_b if raw_b.upper().startswith("SIM") else f"SIM {raw_b}")

    # Worker parallelism mode & clean short split tag (derive real split K from layers[]!)
    spec_lo = str(pl.get("spec") or cfg.get("split_label") or "").lower()
    worker_mode = ""
    if ("tp=2" in spec_lo or "tp2" in spec_lo or cfg.get("worker_tp") == 2) and len(workers) == 2:
        worker_mode = "TP=2"
    elif len(workers) >= 3 and (str(pl.get("policy") or "").lower() == "ep" or "ep" in spec_lo):
        worker_mode = f"EP={len(workers)}"
    elif ("ep=2" in spec_lo or "ep2" in spec_lo or cfg.get("ep_world") == 2) and len(workers) == 2:
        worker_mode = "EP=2"
    elif str(pl.get("policy") or "").lower() == "ep" and len(workers) >= 2:
        worker_mode = f"EP={len(workers)}"

    layers_arr = pl.get("layers") or []
    n_layers_m = max(1, int((topo.get("model") or {}).get("layers") or len(layers_arr) or 40))
    by_l = {int(item.get("layer", i)): item for i, item in enumerate(layers_arr) if isinstance(item, dict)}
    actual_prefix_k: int | None = None
    is_hybrid_interleaved = False
    if by_l:
        first_rem = next((i for i in range(n_layers_m) if not (by_l.get(i) or {}).get("local_complete")), None)
        if first_rem is not None and first_rem > 0:
            actual_prefix_k = first_rem
            if any((by_l.get(i) or {}).get("local_complete") for i in range(first_rem, n_layers_m)):
                is_hybrid_interleaved = True
        elif first_rem == 0:
            actual_prefix_k = 0
        else:
            actual_prefix_k = n_layers_m

    k_val = pl.get("local_layers")
    policy = str(pl.get("policy") or "prefix").lower()
    if k_val is None and spec_lo.startswith("layers:"):
        m_k = re.match(r"^layers:(\d+)", spec_lo)
        if m_k:
            k_val = int(m_k.group(1))
    eff_k = actual_prefix_k if (actual_prefix_k is not None and policy == "prefix") else (int(k_val) if k_val is not None else None)
    if policy == "bitmask":
        short_split = "BITMASK"
    elif spec_lo.startswith("asym-tp2:"):
        short_split = f"ASYM · K={int(k_val)}" if k_val is not None else "ASYM TP=2"
    elif is_hybrid_interleaved and actual_prefix_k is not None:
        short_split = f"HYBRID · L{actual_prefix_k}+"
    elif eff_k is not None and 0 <= eff_k < n_layers_m:
        short_split = f"K={eff_k}" + (f" · {worker_mode}" if worker_mode else "")
    elif eff_k == n_layers_m:
        short_split = f"LOCAL {n_layers_m}L"
    else:
        short_split = _trunc(str(pl.get("spec") or policy).upper(), 18)

    node_count_eff = max(len(nodes), int(rig.get("node_count") or 0))

    # Human-readable hardware headline pieces (honors coalesced twin-tier rig.name cleanly)
    rig_name = str(rig.get("name") or "").strip()
    if "256 / 512 GB" in rig_name and " + " in rig_name:
        hw_coord_txt, hw_worker_txt = [part.strip() for part in rig_name.split(" + ", 1)]
    else:
        if len(coords) > 1:
            base_c = re.sub(r"\s+(?:#?\d|rank\s*\d+)$", "", str(coords[0].get("device") or coords[0].get("label") or "GPU"), flags=re.IGNORECASE)
            hw_coord_txt = f"{len(coords)}× {base_c.replace('NVIDIA ', '').strip()}"
        else:
            c_raw = str(coord0.get("label") or coord0.get("device") or coord0.get("id") or "GPU")
            hw_coord_txt = _strip_rank_and_gpu_parens(c_raw).replace("NVIDIA ", "").strip()

        def _tier_mac_label(raw_base: str, node_obj: dict[str, Any]) -> str:
            """Label M5 Ultra workers strictly by enforced cap or measured wired footprint (never fabricated)."""
            if "M5 Ultra" not in raw_base:
                return raw_base
            nid = str(node_obj.get("id") or "")
            mem_nodes = (clean_run.get("metrics") or {}).get("memory", {}).get("nodes") or []
            used_gib: float | None = None
            for mn in mem_nodes:
                if isinstance(mn, dict) and str(mn.get("node_id") or "") == nid:
                    uv = mn.get("used_gib")
                    if uv is not None:
                        used_gib = float(uv)
                    break
            sim = node_obj.get("simulated") if isinstance(node_obj.get("simulated"), dict) else {}
            sim_cap = float(sim["cap_gib"]) if sim.get("cap_gib") is not None else None
            if (sim_cap is not None and sim_cap <= 80.0) or (used_gib is not None and used_gib <= 78.0):
                tier = "96+ GB"
            elif (sim_cap is not None and sim_cap <= 220.0) or (used_gib is not None and used_gib <= 215.0):
                tier = "256+ GB"
            else:
                tier = "512 GB"
            out = re.sub(r"(?:sim[- ])?(?:96|128|192|256|512)\s*GB\s*M5\s*Ultra", f"{tier} M5 Ultra", raw_base, flags=re.IGNORECASE)
            return out

        if not workers:
            hw_worker_txt = ""
        elif len(workers) == 1:
            w_raw = str(workers[0].get("label") or workers[0].get("device") or workers[0].get("id") or "Worker")
            hw_worker_txt = _tier_mac_label(_strip_rank_and_gpu_parens(w_raw).replace("Apple ", "").strip(), workers[0])
        else:
            bases = [
                _tier_mac_label(
                    _strip_rank_and_gpu_parens(str(w.get("label") or w.get("device") or w.get("id") or "Worker")).replace("Apple ", "").strip(),
                    w,
                )
                for w in workers
            ]
            if len(set(bases)) == 1:
                hw_worker_txt = f"{len(workers)}× {bases[0]}"
            else:
                hw_worker_txt = " + ".join(bases[:2]) + (f" +{len(bases) - 2}" if len(bases) > 2 else "")

    link_parts: list[str] = []
    rig_ics_lo = " ".join(str(ic) for ic in (rig.get("interconnects") or [])).lower()
    intra_confirmed = bool(intra_badge and (not intra_badge.get("synthesized") or ("roce" in rig_ics_lo and "roce" in intra_badge["short"].lower())))
    if intra_confirmed and intra_badge and "roce" in intra_badge["short"].lower():
        link_parts.append(intra_badge["short"])
    if afd_summary:
        link_parts.append(afd_summary)
    if peer_summary:
        link_parts.append(peer_summary)
    hw_links_txt = " + ".join(link_parts)

    return {
        "coords": coords,
        "workers": workers,
        "total_coord_devs": total_coord_devs,
        "node_count_eff": node_count_eff,
        "afd_links": afd_links,
        "peer_links": peer_links,
        "intra_badge": intra_badge,
        "intra_confirmed": intra_confirmed,
        "is_dual_striped": is_dual_striped,
        "is_chain_2mac": is_chain_2mac,
        "is_hetero_star": is_hetero_star,
        "afd_summary": afd_summary,
        "afd_color": afd_color,
        "peer_summary": peer_summary,
        "peer_detail": peer_detail,
        "peer_color": peer_color,
        "sim_pills": sim_pills,
        "short_split": short_split,
        "worker_mode": worker_mode,
        "actual_prefix_k": actual_prefix_k,
        "is_hybrid_interleaved": is_hybrid_interleaved,
        "hw_coord_txt": hw_coord_txt,
        "hw_worker_txt": hw_worker_txt,
        "hw_links_txt": hw_links_txt,
    }


def _select_plot_points(rows: list[dict[str, Any]], max_pts: int = 5) -> list[dict[str, Any]]:
    if len(rows) <= max_pts:
        return rows
    idxs = [0]
    for i in range(1, max_pts - 1):
        idxs.append(round(i * (len(rows) - 1) / (max_pts - 1)))
    idxs.append(len(rows) - 1)
    seen: list[int] = []
    for k in idxs:
        if k not in seen:
            seen.append(k)
    return [rows[k] for k in seen]


def _render_workload_bars(
    bars: list[tuple[str, float, str]],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = "C=1 WORKLOADS",
) -> str:
    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<text x="{x + 18:.1f}" y="{y + 23:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.6">{_esc(title)}</text>',
        f'<text x="{x + w - 18:.1f}" y="{y + 23:.1f}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.5">tok/s</text>',
    ]
    if not bars:
        out.append(
            f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + 8:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="11.5">No C=1 workload bars in receipt</text>'
        )
        return "\n".join(out)

    max_v = max(v for _, v, _ in bars) * 1.06 or 1.0
    label_col = 124.0 if w < 700 else 156.0
    val_col = (88.0 if max_v >= 10000 else 74.0) if w < 700 else (100.0 if max_v >= 10000 else 86.0)
    track_x = x + label_col
    track_w = max(80.0, w - label_col - val_col)
    n = len(bars)
    row_pitch = 32.0 if n <= 4 else 27.0
    start_y = y + (42.0 if n <= 4 else 38.0)

    for idx, (lbl, val, col) in enumerate(bars):
        ry = start_y + idx * row_pitch
        fw = max(4.0, (val / max_v) * track_w)
        out.append(
            f'<text x="{x + 18:.1f}" y="{ry + 12:.1f}" fill="{C_INK2}" font-family="{FONT_UI}" font-size="12.5" font-weight="600">{_esc(_trunc(lbl, 16))}</text>'
            f'<rect x="{track_x:.1f}" y="{ry:.1f}" width="{track_w:.1f}" height="15" rx="2" fill="rgba(255,255,255,0.055)"/>'
            f'<rect x="{track_x:.1f}" y="{ry:.1f}" width="{fw:.1f}" height="15" rx="2" fill="{col}"/>'
            f'<text x="{x + w - 18:.1f}" y="{ry + 12:.1f}" text-anchor="end" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700">{_esc(_fmt(val, 1))}</text>'
        )
    return "\n".join(out)


def _render_concurrency_chart(
    conc_rows: list[dict[str, Any]],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
) -> str:
    pts = _select_plot_points(conc_rows, max_pts=5)
    c_min = int(pts[0]["concurrency"])
    c_max = int(pts[-1]["concurrency"])
    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<text x="{x + 18:.1f}" y="{y + 23:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.6">CONCURRENCY SCALING (C={c_min} → C={c_max})</text>',
        f'<line x1="{x + w - 208:.1f}" y1="{y + 19:.1f}" x2="{x + w - 192:.1f}" y2="{y + 19:.1f}" stroke="{C_MAG_4}" stroke-width="2.5"/>',
        f'<text x="{x + w - 186:.1f}" y="{y + 23:.1f}" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="10">Aggregate</text>',
        f'<line x1="{x + w - 116:.1f}" y1="{y + 19:.1f}" x2="{x + w - 100:.1f}" y2="{y + 19:.1f}" stroke="{C_MAG_5}" stroke-width="1.6" stroke-dasharray="3 2.5"/>',
        f'<text x="{x + w - 94:.1f}" y="{y + 23:.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10">Per-user</text>',
    ]

    agg_vals = [float(p["agg_tok_s"]) for p in pts]
    pu_vals = [
        float(p["per_user_tok_s"]) if p.get("per_user_tok_s") is not None else float(p["agg_tok_s"]) / max(1, int(p["concurrency"]))
        for p in pts
    ]
    y_max = _nice_axis_max(max(agg_vals + pu_vals) * 1.15, steps=3)

    grid_x0 = x + (56.0 if y_max >= 10000 else 46.0)
    grid_x1 = x + w - 18.0
    plot_x0 = grid_x0 + 32.0
    plot_x1 = grid_x1 - 18.0
    y_top = y + 50.0
    y_bot = y + h - 40.0

    def Y(v: float) -> float:
        return y_bot - (max(0.0, v) / y_max) * (y_bot - y_top)

    for k in range(4):
        gv = y_max * k / 3.0
        gy = Y(gv)
        out.append(
            f'<line x1="{grid_x0:.1f}" y1="{gy:.1f}" x2="{grid_x1:.1f}" y2="{gy:.1f}" stroke="{C_GRID}"/>'
            f'<text x="{grid_x0 - 6:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5">{_esc(_fmt(gv, 0))}</text>'
        )

    n = len(pts)
    xs = [plot_x0 + (plot_x1 - plot_x0) * (i / max(1, n - 1)) for i in range(n)]
    agg_xy = [(xs[i], Y(agg_vals[i])) for i in range(n)]
    pu_xy = [(xs[i], Y(pu_vals[i])) for i in range(n)]

    poly_pts = " ".join(
        [f"{agg_xy[0][0]:.1f},{y_bot:.1f}"]
        + [f"{px:.1f},{py:.1f}" for px, py in agg_xy]
        + [f"{agg_xy[-1][0]:.1f},{y_bot:.1f}"]
    )
    pu_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pu_xy)
    agg_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in agg_xy)

    out.append(f'<polygon points="{poly_pts}" fill="url(#magArea)"/>')
    out.append(f'<polyline points="{pu_str}" fill="none" stroke="{C_MAG_5}" stroke-opacity="0.72" stroke-width="1.75" stroke-dasharray="4 3"/>')
    out.append(f'<polyline points="{agg_str}" fill="none" stroke="{C_MAG_4}" stroke-width="2.6" stroke-linejoin="round"/>')

    for i, p in enumerate(pts):
        ax, ay = agg_xy[i]
        ux, uy = pu_xy[i]
        lbl_y = max(y + 42.0, ay - 10.0)
        out.append(
            f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="4.2" fill="{C_MAG_4}" stroke="{C_SCREEN}" stroke-width="1.5"/>'
            f'<text x="{ax:.1f}" y="{lbl_y:.1f}" text-anchor="middle" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{_esc(_fmt(agg_vals[i], 1))}</text>'
            f'<circle cx="{ux:.1f}" cy="{uy:.1f}" r="2.8" fill="{C_MAG_5}" fill-opacity="0.88"/>'
            f'<text x="{ax:.1f}" y="{y_bot + 15:.1f}" text-anchor="middle" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="11" font-weight="700">C={int(p["concurrency"])}</text>'
            f'<text x="{ax:.1f}" y="{y_bot + 29:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.5">{_esc(_fmt(pu_vals[i], 1))}/u</text>'
        )
    return "\n".join(out)


def _render_long_context_chart(
    lc_rows: list[dict[str, Any]],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
) -> str:
    """Capability-gated right-pane fallback when a receipt has <2 concurrency points but >=2 long-context points."""
    pts = _select_plot_points(lc_rows, max_pts=4)
    l_min = str(pts[0].get("actual_tokens_label") or pts[0].get("label") or "")
    l_max = str(pts[-1].get("actual_tokens_label") or pts[-1].get("label") or "")
    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<text x="{x + 18:.1f}" y="{y + 23:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.6">LONG-CONTEXT PREFILL ({_esc(l_min)} → {_esc(l_max)})</text>',
        f'<text x="{x + w - 18:.1f}" y="{y + 23:.1f}" text-anchor="end" fill="{C_CYAN}" font-family="{FONT_MONO}" font-size="10">prefill tok/s · TTFT</text>',
    ]
    vals = [float(p.get("cold_prefill_tok_s") or p.get("cold_decode_tok_s") or 0.0) for p in pts]
    y_max = _nice_axis_max(max(vals) * 1.18 if vals else 100.0, steps=3)

    grid_x0 = x + 52.0
    grid_x1 = x + w - 18.0
    plot_x0 = grid_x0 + 36.0
    plot_x1 = grid_x1 - 24.0
    y_top = y + 50.0
    y_bot = y + h - 40.0

    def Y(v: float) -> float:
        return y_bot - (max(0.0, v) / y_max) * (y_bot - y_top)

    for k in range(4):
        gv = y_max * k / 3.0
        gy = Y(gv)
        out.append(
            f'<line x1="{grid_x0:.1f}" y1="{gy:.1f}" x2="{grid_x1:.1f}" y2="{gy:.1f}" stroke="{C_GRID}"/>'
            f'<text x="{grid_x0 - 6:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5">{_esc(_fmt(gv, 0))}</text>'
        )

    n = len(pts)
    xs = [plot_x0 + (plot_x1 - plot_x0) * (i / max(1, n - 1)) for i in range(n)]
    xy = [(xs[i], Y(vals[i])) for i in range(n)]
    poly_pts = " ".join([f"{xy[0][0]:.1f},{y_bot:.1f}"] + [f"{px:.1f},{py:.1f}" for px, py in xy] + [f"{xy[-1][0]:.1f},{y_bot:.1f}"])
    line_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in xy)
    out.append(f'<polygon points="{poly_pts}" fill="url(#cyanArea)"/>')
    out.append(f'<polyline points="{line_str}" fill="none" stroke="{C_CYAN}" stroke-width="2.5" stroke-linejoin="round"/>')
    for i, p in enumerate(pts):
        px, py = xy[i]
        ttft = p.get("cold_ttft_s")
        sub = f"{_fmt(ttft, 1)}s TTFT" if ttft is not None else ""
        pt_lbl = str(p.get("actual_tokens_label") or p.get("label") or "")
        out.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{C_CYAN}" stroke="{C_SCREEN}" stroke-width="1.5"/>'
            f'<text x="{px:.1f}" y="{max(y + 42.0, py - 10.0):.1f}" text-anchor="middle" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{_esc(_fmt(vals[i], 0))}</text>'
            f'<text x="{px:.1f}" y="{y_bot + 15:.1f}" text-anchor="middle" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{_esc(pt_lbl)}</text>'
            f'<text x="{px:.1f}" y="{y_bot + 29:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.5">{_esc(sub)}</text>'
        )
    return "\n".join(out)


def _render_direction_d_split_box(
    topo: dict[str, Any],
    ta: dict[str, Any],
    node_colors: dict[str, tuple[str, str]],
    feat_pills: list[tuple[str, str, str]],
    *,
    x: float = 40.0,
    y: float = 466.0,
    w: float = 552.0,
    h: float = 102.0,
) -> str:
    """Left half of the Blueprint Band: Mini Direction D + V1 layer-split rail + feature tags."""
    model = topo.get("model") or {}
    nodes = topo.get("nodes") or []
    pl = topo.get("placement") or {}
    feats = model.get("features") or {}
    layers_arr = pl.get("layers") or []
    n_layers = max(1, int(model.get("layers") or len(layers_arr) or 40))

    coord = ta["coords"][0] if ta["coords"] else {"id": "coord", "label": "Coord"}
    coord_id = str(coord.get("id") or "coord")
    c_fill, c_bright = node_colors.get(coord_id, (C_GREEN, C_GREEN_T))
    by_layer = {int(item.get("layer", i)): item for i, item in enumerate(layers_arr) if isinstance(item, dict)}

    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<text x="{x + 14:.1f}" y="{y + 18:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10.5" font-weight="700" letter-spacing="1.4">LAYER SPLIT · {_esc(ta["short_split"].upper())}</text>',
    ]

    # Right-aligned compact feature pills inside header (2-MB PP, Engram L1+L14, EP=2 / TP=2 I/2)
    rx = x + w - 12.0
    for ftxt, ffg, fbd in reversed(feat_pills[:3]):
        p_svg, pw = _pill_svg(rx, y + 6.0, ftxt, fg=ffg, border=fbd, bg=C_PANEL, font_size=9.2, height=18.0, pad_x=7.0, align_right=True)
        if rx - pw > x + 210.0:
            out.append(p_svg)
            rx -= pw + 6.0

    # Mini V1 left-edge bracket when coordinator is multi-GPU (TP>=2)
    has_v1_tp = ta["total_coord_devs"] > 1 and ta["intra_badge"] is not None
    rail_x0 = x + (58.0 if has_v1_tp else 14.0)
    avail_w = (x + w - 14.0) - rail_x0
    pitch = max(3.0, min(12.0, avail_w / n_layers))
    bar_w = max(2.0, pitch - (2.0 if pitch >= 7.0 else 1.1))
    y0 = y + 37.0
    bar_h = 33.0

    if has_v1_tp:
        ib = ta["intra_badge"]
        bx = x + 26.0
        yt = y0 + bar_h * 0.22
        yb = y0 + bar_h * 0.78
        is_spark = "spark" in f"{coord.get('device', '')} {coord.get('label', '')}".lower()
        r0_tag, r1_tag = ("S0", "S1") if is_spark else ("G0", "G1")
        out.append(
            f'<path d="M{bx + 8:.1f} {yt:.1f}H{bx:.1f}V{yb:.1f}H{bx + 8:.1f}" fill="none" stroke="{ib["color"]}" stroke-width="1.2" stroke-opacity="0.82" stroke-dasharray="3 2"/>'
            f'<text x="{rail_x0 - 4:.1f}" y="{yt + 3:.1f}" text-anchor="end" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="7.5">{r0_tag}</text>'
            f'<text x="{rail_x0 - 4:.1f}" y="{yb + 3:.1f}" text-anchor="end" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="7.5">{r1_tag}</text>'
            f'<text x="{x + 15:.1f}" y="{(yt + yb) / 2 + 2.5:.1f}" text-anchor="middle" fill="{ib["color"]}" font-family="{FONT_LAB}" font-size="7.8" font-weight="700" transform="rotate(-90 {x + 15:.1f} {(yt + yb) / 2:.1f})">TP={ta["total_coord_devs"]}</text>'
        )

    eng_layers = set(int(el) for el in (feats.get("engram_layers") or []) if isinstance(el, (int, float)))
    raw_dense = feats.get("dense_layers")
    if isinstance(raw_dense, list):
        dense_set = {int(x) for x in raw_dense if isinstance(x, (int, float))}
    else:
        dense_set = set(range(max(0, int(raw_dense or 0))))
    top_h = bar_h * 0.44
    bot_y = y0 + top_h + 1.5
    bot_h = bar_h - top_h - 1.5

    prev_sig: tuple[tuple[str, int], ...] | None = None
    first_transition: int | None = None

    for i in range(n_layers):
        lx = rail_x0 + i * pitch
        info = by_layer.get(i) or {"local_complete": True, "experts": {coord_id: 1}}
        exps = info.get("experts") or {}
        exp_items = [(str(k), int(v)) for k, v in exps.items() if int(v) > 0]
        sig = tuple(sorted(exp_items))
        if prev_sig is not None and sig != prev_sig and first_transition is None:
            first_transition = i
        prev_sig = sig

        is_dense = i in dense_set
        if info.get("local_complete"):
            out.append(
                f'<rect x="{lx:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="1" '
                f'fill="{c_fill}" fill-opacity="{0.92 if is_dense else 0.66}" stroke="{c_bright}" stroke-opacity="{0.95 if is_dense else 0.54}" stroke-width="{0.85 if is_dense else 0.6}"/>'
            )
            if is_dense:
                out.append(f'<line x1="{lx:.1f}" y1="{y0 + 2.0:.1f}" x2="{lx + bar_w:.1f}" y2="{y0 + 2.0:.1f}" stroke="{c_bright}" stroke-width="1.4"/>')
        else:
            out.append(
                f'<rect x="{lx:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" height="{top_h:.1f}" rx="0.8" fill="{c_fill}" fill-opacity="0.50"/>'
            )
            tot_e = sum(v for _, v in exp_items) or 1
            cy = bot_y
            for idx_e, (nid, cnt) in enumerate(exp_items):
                sh = bot_h * (cnt / tot_e)
                if idx_e == len(exp_items) - 1:
                    sh = max(1.4, (y0 + bar_h) - cy)
                nf, nb = node_colors.get(nid, (C_VIOLET, C_VIOLET_T))
                out.append(
                    f'<rect x="{lx:.1f}" y="{cy:.1f}" width="{bar_w:.1f}" height="{max(1.4, sh):.1f}" rx="0.6" '
                    f'fill="{nf}" fill-opacity="0.86" stroke="{nb}" stroke-opacity="0.65" stroke-width="0.5"/>'
                )
                cy += sh

        if i in eng_layers:
            cx = lx + bar_w / 2.0
            out.append(
                f'<line x1="{cx:.1f}" y1="{y0 - 7:.1f}" x2="{cx:.1f}" y2="{y0:.1f}" stroke="{C_GREEN_T}" stroke-width="1.15"/>'
                f'<circle cx="{cx:.1f}" cy="{y0 - 7:.1f}" r="1.8" fill="{C_GREEN_T}"/>'
            )

    # Vertical split divider derived from actual layers[] (never contradicts layers[] on hybrid models or CED != K)
    policy = str(pl.get("policy") or "prefix").lower()
    spec_str = str(pl.get("spec") or "").strip().lower()
    ced_val = int(feats["ced_boundary"]) if (feats.get("ced_boundary") and 0 < int(feats["ced_boundary"]) < n_layers) else None
    actual_k = ta.get("actual_prefix_k")
    is_hybrid = bool(ta.get("is_hybrid_interleaved"))

    div_layer: int | None = None
    div_tag = ""
    extra_ced_layer: int | None = None
    if spec_str.startswith("asym-tp2:"):
        parts_a = spec_str.split(":")
        if len(parts_a) >= 3 and parts_a[2].isdigit():
            k1_val = int(parts_a[2])
            loc_cnt = int(pl.get("local_layers") or 0)
            div_layer = k1_val if 0 < k1_val < n_layers else first_transition
            div_tag = f"asym L0..{k1_val - 1} ({loc_cnt} local MoE)"
    elif policy == "prefix":
        if is_hybrid and actual_k is not None and 0 < actual_k < n_layers:
            div_layer = actual_k
            div_tag = f"L{actual_k}+ hybrid"
        elif actual_k is not None and 0 < actual_k < n_layers:
            div_layer = actual_k
            div_tag = f"K={actual_k} CED" if ced_val == actual_k else f"K={actual_k}"
            if ced_val is not None and ced_val != actual_k:
                extra_ced_layer = ced_val
        elif pl.get("local_layers") is not None and 0 < int(pl["local_layers"]) < n_layers:
            div_layer = int(pl["local_layers"])
            div_tag = f"K={div_layer} CED" if ced_val == div_layer else f"K={div_layer}"
            if ced_val is not None and ced_val != div_layer:
                extra_ced_layer = ced_val
    elif policy == "ep" and first_transition is not None and 0 < first_transition < n_layers:
        div_layer = first_transition
        div_tag = f"L{div_layer} split"
    elif ced_val is not None:
        div_layer = ced_val
        div_tag = f"CED L{ced_val}"

    if div_layer is not None:
        dx = rail_x0 + div_layer * pitch - (pitch - bar_w) / 2.0
        out.append(f'<line x1="{dx:.1f}" y1="{y0 - 4:.1f}" x2="{dx:.1f}" y2="{y0 + bar_h + 4:.1f}" stroke="{C_MAG_4}" stroke-width="1.6"/>')
    if extra_ced_layer is not None:
        cx_ced = rail_x0 + extra_ced_layer * pitch - (pitch - bar_w) / 2.0
        out.append(f'<line x1="{cx_ced:.1f}" y1="{y0 - 4:.1f}" x2="{cx_ced:.1f}" y2="{y0 + bar_h + 4:.1f}" stroke="{C_CYAN}" stroke-width="1.2" stroke-dasharray="3 2"/>')

    # Bottom micro-legend inside left box (honors actual layers[] boundary, never clips unnecessarily)
    c_leg = ta["hw_coord_txt"].replace("RTX PRO ", "RTX ")
    w_leg_base = ta["hw_worker_txt"].replace(" GB M5 Ultra", "G M5U").replace("M5 Ultra", "M5U")
    spans: list[str] = []
    if policy == "bitmask":
        loc_n = sum(1 for i in range(n_layers) if (by_layer.get(i) or {}).get("local_complete"))
        rem_n = n_layers - loc_n
        w_col = node_colors.get(str(ta["workers"][0].get("id")), (C_VIOLET, C_VIOLET_T))[1] if ta["workers"] else C_VIOLET_T
        spans.append(f'<tspan fill="{c_bright}">{loc_n}L {_esc(_trunc(c_leg, 22))} (bitmask)</tspan>')
        if rem_n > 0:
            spans.append(f'<tspan fill="{w_col}">{rem_n}L {_esc(_trunc(w_leg_base or "Worker", 22))} MoE</tspan>')
    elif is_hybrid and actual_k is not None and 0 < actual_k < n_layers:
        loc_n = sum(1 for i in range(n_layers) if (by_layer.get(i) or {}).get("local_complete"))
        rem_n = n_layers - loc_n
        w_col = node_colors.get(str(ta["workers"][0].get("id")), (C_VIOLET, C_VIOLET_T))[1] if ta["workers"] else C_VIOLET_T
        spans.append(f'<tspan fill="{c_bright}">L0..{actual_k - 1} + {loc_n - actual_k}L {_esc(_trunc(c_leg, 18))}</tspan>')
        spans.append(f'<tspan fill="{w_col}">{rem_n}L {_esc(_trunc(w_leg_base or "Worker", 18))} MoE</tspan>')
    elif policy == "prefix" and div_layer is not None and 0 < div_layer < n_layers:
        w_mode_s = f" {ta['worker_mode']}" if ta["worker_mode"] else ""
        w_col = node_colors.get(str(ta["workers"][0].get("id")), (C_VIOLET, C_VIOLET_T))[1] if ta["workers"] else C_VIOLET_T
        spans.append(f'<tspan fill="{c_bright}">L0..{div_layer - 1} {_esc(_trunc(c_leg, 24))}</tspan>')
        spans.append(f'<tspan fill="{w_col}">L{div_layer}..{n_layers - 1} {_esc(_trunc(w_leg_base + w_mode_s, 28))} MoE</tspan>')
    else:
        label_map = {str(n.get("id")): _short_node_label(str(n.get("label") or n.get("device") or n.get("id"))) for n in nodes}
        groups: list[tuple[tuple[tuple[str, int], ...], int, int]] = []
        for i in range(n_layers):
            info = by_layer.get(i) or {"experts": {coord_id: 1}}
            sig = tuple(sorted((str(k), int(v)) for k, v in (info.get("experts") or {}).items() if int(v) > 0))
            if groups and groups[-1][0] == sig and groups[-1][2] == i - 1:
                groups[-1] = (sig, groups[-1][1], i)
            else:
                groups.append((sig, i, i))
        for sig, s0, s1 in groups[:2]:
            rng = f"L{s0}..{s1}" if s0 != s1 else f"L{s0}"
            if len(sig) == 1:
                nid = sig[0][0]
                col = node_colors.get(nid, (C_VIOLET, C_VIOLET_T))[1]
                spans.append(f'<tspan fill="{col}">{_esc(rng)} {_esc(_trunc(label_map.get(nid, nid), 18))}</tspan>')
            else:
                desc = "+".join(label_map.get(nid, nid) for nid, _ in sig[:2])
                col = C_CYAN if any(node_colors.get(nid, ("", ""))[1] == C_CYAN for nid, _ in sig) else C_VIOLET_T
                spans.append(f'<tspan fill="{col}">{_esc(rng)} EP({_esc(_trunc(desc, 18))})</tspan>')

    if div_tag:
        spans.append(f'<tspan fill="{C_MAG_4}">{_esc(div_tag)}</tspan>')
    if extra_ced_layer is not None:
        spans.append(f'<tspan fill="{C_CYAN}">CED L{extra_ced_layer}</tspan>')

    if spans:
        out.append(
            f'<text x="{x + 14:.1f}" y="{y + h - 10:.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.2">{"  ·  ".join(spans)}</text>'
        )
    return "\n".join(out)


def _render_cluster_fabric_graph_box(
    topo: dict[str, Any],
    ta: dict[str, Any],
    node_colors: dict[str, tuple[str, str]],
    sim_disclosure: str | None = None,
    *,
    x: float = 608.0,
    y: float = 466.0,
    w: float = 552.0,
    h: float = 102.0,
) -> str:
    """Right half of the Blueprint Band: Explicit Cluster Fabric Graph with lighter-weight wires."""
    coords = ta["coords"]
    workers = ta["workers"]
    coord = coords[0] if coords else {"id": "coord", "label": "Coordinator"}
    c_lbl = _trunc(ta["hw_coord_txt"].replace("RTX PRO ", "RTX "), 18) if len(coords) > 1 else _readable_graph_label(str(coord.get("label") or coord.get("device") or "Coord"))
    ib = ta["intra_badge"]
    n_eff = ta["node_count_eff"]
    afd_tok = _short_link_token(ta["afd_links"][0]) if ta["afd_links"] else "AFD"
    peer_tok = _short_link_token(ta["peer_links"][0]) if ta["peer_links"] else ""

    if not workers:
        topo_tag = f"{n_eff}-NODE LOCAL-ONLY"
        tag_col = C_GREEN_T
    elif ta["is_dual_striped"]:
        afd_pfx = f"{len(ta['afd_links'])}×{afd_tok}" if ta["afd_links"] else "DUAL"
        topo_tag = f"{n_eff}-NODE DUAL-LINK · {afd_pfx}" + (f" + {peer_tok}" if peer_tok else "")
        tag_col = C_CYAN if (ta["peer_links"] and ta["peer_links"][0]["medium"] in ("tb5", "rdma")) else ta["afd_color"]
    elif ta["is_chain_2mac"]:
        topo_tag = f"{n_eff}-NODE CHAIN · {afd_tok}" + (f" + {peer_tok}" if peer_tok else "")
        tag_col = C_CYAN if (ta["peer_links"] and ta["peer_links"][0]["medium"] in ("tb5", "rdma")) else ta["afd_color"]
    elif ta["is_hetero_star"]:
        topo_tag = f"{n_eff}-NODE {'MIXED FABRIC' if len({l['medium'] for l in ta['afd_links']}) > 1 else 'STAR FABRIC'}"
        tag_col = C_CYAN if any(l["medium"] in ("rdma", "tb5") for l in ta["afd_links"]) else C_INK2
    elif ta.get("intra_confirmed") and ib and "roce" in ib["short"].lower():
        topo_tag = f"{n_eff}-NODE AFD · {ib['short'].upper()}"
        tag_col = C_CYAN
    else:
        topo_tag = f"{n_eff}-NODE AFD"
        tag_col = C_INK2

    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<text x="{x + 14:.1f}" y="{y + 18:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10.5" font-weight="700" letter-spacing="1.4">CLUSTER FABRIC GRAPH</text>',
        f'<text x="{x + w - 14:.1f}" y="{y + 18:.1f}" text-anchor="end" fill="{tag_col}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">{_esc(_trunc(topo_tag, 38))}</text>',
    ]

    cy = y + (52.0 if sim_disclosure else 57.0)

    def _left_v1_bracket(bx_right: float, y_center: float, half_h: float, short_lbl: str) -> str:
        if not ib:
            return ""
        bx = bx_right - 7.0
        return (
            f'<path d="M{bx_right:.1f} {y_center - half_h:.1f}H{bx:.1f}V{y_center + half_h:.1f}H{bx_right:.1f}" '
            f'fill="none" stroke="{ib["color"]}" stroke-width="1.15" stroke-opacity="0.72" stroke-dasharray="3 2"/>'
            f'<text x="{bx - 6:.1f}" y="{y_center + 3:.1f}" text-anchor="middle" fill="{ib["color"]}" fill-opacity="0.88" '
            f'font-family="{FONT_LAB}" font-size="7.4" font-weight="700" transform="rotate(-90 {bx - 6:.1f} {y_center:.1f})">{_esc(short_lbl)}</text>'
        )

    if not workers:
        # Shape 1: Local-only coordinator
        cx0, cw = x + (w - 220.0) / 2.0, 220.0
        out.append(_left_v1_bracket(cx0 - 4.0, cy, 12.0, f"TP={ta['total_coord_devs']}"))
        out.append(
            f'<rect x="{cx0:.1f}" y="{cy - 18:.1f}" width="{cw:.1f}" height="36" rx="3" fill="rgba(118,167,19,0.14)" stroke="{C_GREEN_T}" stroke-opacity="0.70" stroke-width="1"/>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{_esc(c_lbl)}</text>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy + 11:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.4">All layers local · 0 remote workers</text>'
        )
    elif ta["is_dual_striped"] and len(workers) == 2:
        # Shape 4: 3-Node Dual-Link Triangle (all labels derived strictly from actual link media/speeds)
        cx0, cw = x + 36.0, 140.0
        out.append(_left_v1_bracket(cx0 - 4.0, cy, 13.0, f"PCIe TP={ta['total_coord_devs']}" if ib and ib["medium"] == "pcie" else f"TP={ta['total_coord_devs']}"))
        afd0 = ta["afd_links"][0] if ta["afd_links"] else None
        is_eth_dual = afd0 is not None and afd0["medium"] == "eth"
        c_sub = f"{len(ta['afd_links'])}× NIC Striped TX/RX" if is_eth_dual else f"{len(ta['afd_links'])}× {afd_tok} direct"
        out.append(
            f'<rect x="{cx0:.1f}" y="{cy - 21:.1f}" width="{cw:.1f}" height="42" rx="3" fill="rgba(118,167,19,0.14)" stroke="{C_GREEN_T}" stroke-opacity="0.68" stroke-width="1"/>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy - 4:.1f}" text-anchor="middle" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{_esc(c_lbl)}</text>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy + 10:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.2">{_esc(c_sub)}</text>'
        )
        wx0, ww = x + 302.0, 146.0
        wy0, wy1 = cy - 15.0, cy + 15.0
        mid_x = (cx0 + cw + wx0) / 2.0
        afd_col = afd0["color"] if afd0 else C_WIRE_T
        agg_s = (
            f"2× {afd0['gbps']:g} GbE" if (is_eth_dual and afd0["gbps"]) else
            f"2× {_short_link_token(afd0)}" if afd0 else "2× Direct"
        )
        out.append(
            f'<path d="M{cx0 + cw:.1f} {cy - 7:.1f}H{mid_x - 24:.1f}L{mid_x + 24:.1f} {wy0:.1f}H{wx0:.1f}" fill="none" stroke="{afd_col}" stroke-width="1.2" stroke-opacity="0.72"/>'
            f'<path d="M{cx0 + cw:.1f} {cy + 7:.1f}H{mid_x - 24:.1f}L{mid_x + 24:.1f} {wy1:.1f}H{wx0:.1f}" fill="none" stroke="{afd_col}" stroke-width="1.2" stroke-opacity="0.72"/>'
            f'<rect x="{mid_x - 45:.1f}" y="{cy - 13:.1f}" width="90" height="26" rx="3" fill="{C_PANEL}" stroke="{afd_col}" stroke-opacity="0.48" stroke-width="0.9"/>'
            f'<text x="{mid_x:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{afd_col}" font-family="{FONT_MONO}" font-size="9.0" font-weight="600">{_esc(_trunc(agg_s, 14))}</text>'
            f'<text x="{mid_x:.1f}" y="{cy + 9:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="7.8">parallel direct</text>'
        )
        w0, w1 = workers[0], workers[1]
        _, w0_b = node_colors.get(str(w0.get("id")), (C_VIOLET, C_VIOLET_T))
        _, w1_b = node_colors.get(str(w1.get("id")), (C_VIOLET_2, C_VIOLET_2_T))
        sfx = " · I/2" if ta["worker_mode"] == "TP=2" else ""
        w0_l = _readable_graph_label(str(w0.get("label") or w0.get("device"))) + sfx
        w1_l = _readable_graph_label(str(w1.get("label") or w1.get("device"))) + sfx
        out.append(
            f'<rect x="{wx0:.1f}" y="{wy0 - 10.5:.1f}" width="{ww:.1f}" height="21" rx="3" fill="rgba(125,119,242,0.16)" stroke="{w0_b}" stroke-width="1"/>'
            f'<text x="{wx0 + ww / 2:.1f}" y="{wy0 + 3.2:.1f}" text-anchor="middle" fill="{w0_b}" font-family="{FONT_MONO}" font-size="8.8" font-weight="700">{_esc(_trunc(w0_l, 24))}</text>'
            f'<rect x="{wx0:.1f}" y="{wy1 - 10.5:.1f}" width="{ww:.1f}" height="21" rx="3" fill="rgba(196,181,253,0.14)" stroke="{w1_b}" stroke-width="1"/>'
            f'<text x="{wx0 + ww / 2:.1f}" y="{wy1 + 3.2:.1f}" text-anchor="middle" fill="{w1_b}" font-family="{FONT_MONO}" font-size="8.8" font-weight="700">{_esc(_trunc(w1_l, 24))}</text>'
        )
        px = wx0 + ww + 12.0
        plk0 = ta["peer_links"][0] if ta["peer_links"] else None
        if plk0 and plk0["medium"] == "tb5":
            p_top = plk0["short"].replace(" RDMA", "")
            p_bot = f"RDMA {plk0['detail'].split('·')[0].strip()}" if plk0["detail"] else "RDMA"
        elif plk0:
            p_top = _short_link_token(plk0)
            p_bot = plk0["detail"] or plk0["short"]
        else:
            p_top, p_bot = "Peer", ""
        out.append(
            f'<path d="M{wx0 + ww + 3:.1f} {wy0:.1f}H{px:.1f}V{wy1:.1f}H{wx0 + ww + 3:.1f}" fill="none" stroke="{ta["peer_color"]}" stroke-width="1.25" stroke-opacity="0.78" stroke-dasharray="3.5 2.5"/>'
            f'<text x="{px + 7:.1f}" y="{cy - 2:.1f}" fill="{ta["peer_color"]}" font-family="{FONT_MONO}" font-size="8.6" font-weight="600">{_esc(_trunc(p_top, 12))}</text>'
            f'<text x="{px + 7:.1f}" y="{cy + 9.5:.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="7.6">{_esc(_trunc(p_bot, 12))}</text>'
        )
    elif ta["is_chain_2mac"] and len(workers) == 2:
        # Shape 3: 3-Node Chain (2-Mac EP=2 / single_10gbe)
        cx0, cw = x + 32.0, 128.0
        out.append(_left_v1_bracket(cx0 - 4.0, cy, 12.0, f"TP={ta['total_coord_devs']}"))
        ib_sub = ib["short"] if (ib and not ib.get("synthesized")) else (f"TP={ta['total_coord_devs']}" if ib else "CUDA Coord")
        out.append(
            f'<rect x="{cx0:.1f}" y="{cy - 18:.1f}" width="{cw:.1f}" height="36" rx="3" fill="rgba(118,167,19,0.14)" stroke="{C_GREEN_T}" stroke-opacity="0.68" stroke-width="1"/>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="9.4" font-weight="700">{_esc(c_lbl)}</text>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy + 11:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.0">{_esc(ib_sub)}</text>'
        )
        lx0, lx1 = cx0 + cw, cx0 + cw + 72.0
        out.append(
            f'<line x1="{lx0:.1f}" y1="{cy:.1f}" x2="{lx1:.1f}" y2="{cy:.1f}" stroke="{ta["afd_color"]}" stroke-width="1.25" stroke-opacity="0.72"/>'
            f'<text x="{(lx0 + lx1) / 2:.1f}" y="{cy - 6:.1f}" text-anchor="middle" fill="{ta["afd_color"]}" font-family="{FONT_MONO}" font-size="8.8" font-weight="600">{_esc(_trunc(ta["afd_summary"], 14))}</text>'
            f'<text x="{(lx0 + lx1) / 2:.1f}" y="{cy + 12:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="7.8">AFD wire</text>'
        )
        w0, w1 = workers[0], workers[1]
        _, w0_b = node_colors.get(str(w0.get("id")), (C_VIOLET, C_VIOLET_T))
        _, w1_b = node_colors.get(str(w1.get("id")), (C_VIOLET_2, C_VIOLET_2_T))
        r0x, rw = lx1, 102.0
        w0_l = _readable_graph_label(str(w0.get("label") or w0.get("device")))
        w1_l = _readable_graph_label(str(w1.get("label") or w1.get("device")))
        w0_sub = "E 0–191 · relay" if "0..192" in str(w0.get("label") or "") else ("TP=2 I/2 · relay" if ta["worker_mode"] == "TP=2" else "Rank 0 · relay")
        w1_sub = "E 192–383" if "192..384" in str(w1.get("label") or "") else ("TP=2 I/2" if ta["worker_mode"] == "TP=2" else "Rank 1")
        out.append(
            f'<rect x="{r0x:.1f}" y="{cy - 18:.1f}" width="{rw:.1f}" height="36" rx="3" fill="rgba(125,119,242,0.16)" stroke="{w0_b}" stroke-width="1"/>'
            f'<text x="{r0x + rw / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{w0_b}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">{_esc(w0_l)}</text>'
            f'<text x="{r0x + rw / 2:.1f}" y="{cy + 11:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.0">{_esc(w0_sub)}</text>'
        )
        px0, px1 = r0x + rw, r0x + rw + 102.0
        out.append(
            f'<line x1="{px0:.1f}" y1="{cy - 2.2:.1f}" x2="{px1:.1f}" y2="{cy - 2.2:.1f}" stroke="{ta["peer_color"]}" stroke-width="1.15" stroke-opacity="0.72" stroke-dasharray="4 2"/>'
            f'<line x1="{px0:.1f}" y1="{cy + 2.2:.1f}" x2="{px1:.1f}" y2="{cy + 2.2:.1f}" stroke="{ta["peer_color"]}" stroke-width="1.15" stroke-opacity="0.72" stroke-dasharray="4 2"/>'
            f'<text x="{(px0 + px1) / 2:.1f}" y="{cy - 7:.1f}" text-anchor="middle" fill="{ta["peer_color"]}" font-family="{FONT_MONO}" font-size="8.8" font-weight="600">{_esc(ta["peer_summary"] or "Peer")}</text>'
            f'<text x="{(px0 + px1) / 2:.1f}" y="{cy + 13:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="7.8">{_esc(ta["peer_detail"] or "")}</text>'
        )
        r1x = px1
        out.append(
            f'<rect x="{r1x:.1f}" y="{cy - 18:.1f}" width="{rw:.1f}" height="36" rx="3" fill="rgba(196,181,253,0.14)" stroke="{w1_b}" stroke-width="1"/>'
            f'<text x="{r1x + rw / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{w1_b}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">{_esc(w1_l)}</text>'
            f'<text x="{r1x + rw / 2:.1f}" y="{cy + 11:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.0">{_esc(w1_sub)}</text>'
        )
    elif ta["is_hetero_star"] and len(workers) >= 2:
        # Shape 5: Multi-Worker Star (2..N workers, supports 3+ workers cleanly without dropping nodes!)
        cx0, cw = x + 28.0, 134.0
        out.append(_left_v1_bracket(cx0 - 4.0, cy, 12.0, f"TP={ta['total_coord_devs']}"))
        out.append(
            f'<rect x="{cx0:.1f}" y="{cy - 20:.1f}" width="{cw:.1f}" height="40" rx="3" fill="rgba(118,167,19,0.14)" stroke="{C_GREEN_T}" stroke-opacity="0.68" stroke-width="1"/>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy - 3:.1f}" text-anchor="middle" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{_esc(c_lbl)}</text>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy + 10:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.2">Coordinator</text>'
        )
        has_p = bool(ta["peer_links"])
        wx0 = x + w - (216.0 if has_p else 156.0)
        ww = 140.0
        shown_w = workers[:3]
        extra_w = len(workers) - len(shown_w)
        if len(shown_w) == 2:
            row_ys = [cy - 16.0, cy + 16.0]
            box_h = 21.0
        else:
            row_ys = [cy - 21.0, cy, cy + 21.0]
            box_h = 16.5
        for wi, (wk, wy) in enumerate(zip(shown_w, row_ys)):
            wid = str(wk.get("id"))
            lk = next((l for l in ta["afd_links"] if l["to"] == wid or l["from"] == wid), ta["afd_links"][wi] if wi < len(ta["afd_links"]) else None)
            lcol = lk["color"] if lk else C_WIRE_T
            ltxt = lk["short"] if lk else "AFD"
            nf, nb = node_colors.get(wid, (C_VIOLET, C_VIOLET_T))
            wl = _readable_graph_label(str(wk.get("label") or wk.get("device") or wid))
            if extra_w > 0 and wi == len(shown_w) - 1:
                wl = f"{_trunc(wl, 12)} +{extra_w}"
            src_y = cy + (-8.0 if wi == 0 else (8.0 if wi == len(shown_w) - 1 else 0.0))
            out.append(
                f'<path d="M{cx0 + cw:.1f} {src_y:.1f}H{cx0 + cw + 22:.1f}L{cx0 + cw + 42:.1f} {wy:.1f}H{wx0:.1f}" fill="none" stroke="{lcol}" stroke-width="1.2" stroke-opacity="0.72"/>'
                f'<text x="{(cx0 + cw + 42 + wx0) / 2:.1f}" y="{wy - 3.5:.1f}" text-anchor="middle" fill="{lcol}" font-family="{FONT_MONO}" font-size="{8.2 if len(shown_w) > 2 else 8.8:.1f}" font-weight="600">{_esc(_trunc(ltxt, 16))}</text>'
                f'<rect x="{wx0:.1f}" y="{wy - box_h / 2:.1f}" width="{ww:.1f}" height="{box_h:.1f}" rx="3" fill="{nf}" fill-opacity="0.16" stroke="{nb}" stroke-width="1"/>'
                f'<text x="{wx0 + ww / 2:.1f}" y="{wy + 3.0:.1f}" text-anchor="middle" fill="{nb}" font-family="{FONT_MONO}" font-size="{8.6 if len(shown_w) > 2 else 9.2:.1f}" font-weight="700">{_esc(_trunc(wl, 20))}</text>'
            )
        if has_p:
            px = wx0 + ww + 10.0
            plk0 = ta["peer_links"][0]
            out.append(
                f'<path d="M{wx0 + ww + 3:.1f} {row_ys[0]:.1f}H{px:.1f}V{row_ys[-1]:.1f}H{wx0 + ww + 3:.1f}" fill="none" stroke="{plk0["color"]}" stroke-width="1.2" stroke-opacity="0.75" stroke-dasharray="3 2"/>'
                f'<text x="{px + 6:.1f}" y="{cy + 3:.1f}" fill="{plk0["color"]}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600">{_esc(_short_link_token(plk0))}</text>'
            )
    else:
        # Shape 2: 2-Node (1 Coord or Multi-GPU Coord -> 1 Worker, incl. 2× DGX Spark 400G RoCEv2 TP=2)
        cx0, cw = x + 64.0, 160.0
        if ib:
            ib_top = _short_link_token(ib) if ib.get("medium") else ib["short"].split()[0]
            out.append(
                f'<path d="M{cx0 - 4:.1f} {cy - 12:.1f}H{cx0 - 12:.1f}V{cy + 12:.1f}H{cx0 - 4:.1f}" fill="none" stroke="{ib["color"]}" stroke-width="1.2" stroke-opacity="0.78" stroke-dasharray="3.5 2"/>'
                f'<text x="{cx0 - 18:.1f}" y="{cy - 1:.1f}" text-anchor="end" fill="{ib["color"]}" font-family="{FONT_MONO}" font-size="8.0" font-weight="600">{_esc(_trunc(ib_top, 9))}</text>'
                f'<text x="{cx0 - 18:.1f}" y="{cy + 10:.1f}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="7.6">TP={ta["total_coord_devs"]}</text>'
            )
        ib_sub = ib["short"] if (ib and not ib.get("synthesized")) else (f"TP={ta['total_coord_devs']} Coordinator" if ib else "CUDA Coordinator")
        out.append(
            f'<rect x="{cx0:.1f}" y="{cy - 19:.1f}" width="{cw:.1f}" height="38" rx="3" fill="rgba(118,167,19,0.14)" stroke="{C_GREEN_T}" stroke-opacity="0.68" stroke-width="1"/>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="9.8" font-weight="700">{_esc(c_lbl)}</text>'
            f'<text x="{cx0 + cw / 2:.1f}" y="{cy + 11:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.2">{_esc(ib_sub)}</text>'
        )
        lx0, lx1 = cx0 + cw, x + w - 168.0
        afd_lbl = ta["afd_summary"] or "AFD Wire"
        rtt_s = ta["afd_links"][0]["detail"] if (ta["afd_links"] and ta["afd_links"][0]["detail"]) else "AFD RPC"
        out.append(
            f'<line x1="{lx0:.1f}" y1="{cy:.1f}" x2="{lx1:.1f}" y2="{cy:.1f}" stroke="{ta["afd_color"]}" stroke-width="1.25" stroke-opacity="0.72"/>'
            f'<text x="{(lx0 + lx1) / 2:.1f}" y="{cy - 6:.1f}" text-anchor="middle" fill="{ta["afd_color"]}" font-family="{FONT_MONO}" font-size="9.5" font-weight="600">{_esc(afd_lbl)}</text>'
            f'<text x="{(lx0 + lx1) / 2:.1f}" y="{cy + 12:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.2">{_esc(rtt_s)}</text>'
        )
        w0 = workers[0]
        _, w0_b = node_colors.get(str(w0.get("id")), (C_VIOLET, C_VIOLET_T))
        w0_l = _readable_graph_label(str(w0.get("label") or w0.get("device") or "Worker"))
        wx0, ww = lx1, 150.0
        w0_sub = "Metal 4 Worker" if str(w0.get("kind") or "").lower() == "metal" else "CUDA Worker"
        out.append(
            f'<rect x="{wx0:.1f}" y="{cy - 19:.1f}" width="{ww:.1f}" height="38" rx="3" fill="rgba(125,119,242,0.16)" stroke="{w0_b}" stroke-width="1"/>'
            f'<text x="{wx0 + ww / 2:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{w0_b}" font-family="{FONT_MONO}" font-size="9.8" font-weight="700">{_esc(w0_l)}</text>'
            f'<text x="{wx0 + ww / 2:.1f}" y="{cy + 11:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.2">{w0_sub}</text>'
        )

    if sim_disclosure:
        out.append(
            f'<text x="{x + 14:.1f}" y="{y + h - 8:.1f}" fill="{C_WARN}" font-family="{FONT_MONO}" font-size="8.4" font-weight="600">{_esc(_trunc(sim_disclosure, 96))}</text>'
        )
    return "\n".join(out)


def render_summary_card_svg(run: dict[str, Any]) -> str:
    """Render a deterministic 1200x675 B1 Refined pure-SVG benchmark summary card."""
    clean_run = schema_mod.sanitize_ips(run)
    topo = clean_run.get("topology") or {}
    model = topo.get("model") or {}
    nodes = [n for n in (topo.get("nodes") or []) if isinstance(n, dict)]
    placement = topo.get("placement") or {}
    cfg = clean_run.get("config") or {}
    rig = clean_run.get("rig") or {}
    metrics = clean_run.get("metrics") or {}
    c1 = metrics.get("c1") or {}
    mem = metrics.get("memory") or {}
    parity = metrics.get("parity") or {}
    roofline = metrics.get("roofline") if isinstance(metrics.get("roofline"), dict) else None
    feats = model.get("features") or {}
    drafter_obj = model.get("drafter") if isinstance(model.get("drafter"), dict) else None
    raw_drafter_name = cfg.get("drafter_name") or (drafter_obj.get("name") if drafter_obj else None)
    is_copy_drafter = bool(raw_drafter_name and "copy-drafter" in str(raw_drafter_name).lower())
    drafter_enabled = (bool(cfg.get("drafter_enabled")) or bool(drafter_obj)) and not is_copy_drafter
    drafter_name = None if is_copy_drafter else raw_drafter_name
    drafter_block = None if is_copy_drafter else (drafter_obj.get("block") if drafter_obj else None)
    drafter_verify = None if is_copy_drafter else (drafter_obj.get("verify_block") if drafter_obj else None)

    if drafter_enabled and drafter_name:
        dn = str(drafter_name)
        has_verify = bool(drafter_verify and f"b={drafter_verify}" in dn.lower())
        if drafter_block and f"-{drafter_block}" not in dn and f"×{drafter_block}" not in dn:
            drafter_pill = f"{dn}-{drafter_block}" + (f" (B={drafter_verify})" if (drafter_verify and not has_verify) else "")
        else:
            drafter_pill = f"{dn} (B={drafter_verify})" if (drafter_verify and not has_verify) else dn
    else:
        drafter_pill = None

    node_colors = _node_silicon_colors(nodes)
    ta = _analyze_topology(clean_run)

    # First-class simulated hardware metadata & disclosure
    node_sim_by_id: dict[str, dict[str, Any]] = {}
    for n in nodes:
        if isinstance(n.get("simulated"), dict):
            node_sim_by_id[str(n.get("id") or "")] = n["simulated"]
    primary_sim: dict[str, Any] | None = (
        rig.get("simulated") if isinstance(rig.get("simulated"), dict) else None
    )
    sim_cap_violations = schema_mod.check_simulated_caps(clean_run)

    sim_disclosure: str | None = None
    if primary_sim:
        sim_tgt = str(primary_sim.get("target") or "target")
        sim_host = str(primary_sim.get("host_device") or "")
        sim_cap = primary_sim.get("cap_gib")
        disc_parts = [f"simulated {sim_tgt}:"]
        if sim_host:
            disc_parts.append(sim_host)
        if sim_cap is not None:
            disc_parts.append(f"capped at {float(sim_cap):g} GiB")
        sim_disclosure = " ".join(disc_parts)

    model_name = _trunc(str(model.get("name") or clean_run.get("title") or "HybridAFD Run"), 34)
    quant = str(model.get("quant") or "").strip()
    if quant.lower() == "unknown":
        quant = ""
    else:
        quant = re.sub(r"\s*\(group_size=[^)]+\)", "", quant, flags=re.IGNORECASE).strip()
    date_str = _date_label(clean_run.get("timestamp_utc"))

    # Concise model spec (right-aligned on Row 2, never truncates awkwardly)
    spec_parts: list[str] = []
    if model.get("params_total_b"):
        pt = float(model["params_total_b"])
        pa = model.get("params_active_b")
        spec_parts.append(f"{pt:g}B ({float(pa):g}B act)" if pa else f"{pt:g}B")
    if model.get("layers"):
        spec_parts.append(f"{int(model['layers'])}L")
    if model.get("experts"):
        ek = f"{int(model['experts'])}E"
        if model.get("topk"):
            ek += f" top-{int(model['topk'])}"
        spec_parts.append(ek)
    spec_line = " · ".join(spec_parts)

    # ── KPI 1: C=1 DECODE (strictly C=1, never B=32) ──
    c1_title = "C=1 POOLED DECODE"
    c1_val = c1.get("pooled_tok_s")
    if c1_val is None and c1.get("code_tok_s") is not None:
        c1_title = "C=1 CODE DECODE"
        c1_val = c1.get("code_tok_s")
    elif c1_val is None and c1.get("decode_tok_s") is not None:
        c1_title = "C=1 DECODE"
        c1_val = c1.get("decode_tok_s")

    d_tag = drafter_pill or "Undrafted decode"
    if c1.get("code_tok_s") is not None and c1_title == "C=1 POOLED DECODE" and abs(float(c1["code_tok_s"]) - float(c1_val or 0)) > 0.5:
        c1_sub = f"{d_tag} · Code {_fmt(c1['code_tok_s'], 1)} tok/s"
    elif c1.get("code_ttft_s") is not None:
        c1_sub = f"{d_tag} · {_fmt(float(c1['code_ttft_s']) * 1000.0, 0)} ms TTFT"
    else:
        c1_sub = d_tag

    n_prompts = len(c1.get("prompts") or {})
    if c1.get("math_tok_s") is not None and c1.get("prose_tok_s") is not None:
        c1_meta = f"Math {_fmt(c1['math_tok_s'], 1)} · Prose {_fmt(c1['prose_tok_s'], 1)} tok/s"
    elif n_prompts:
        c1_meta = f"{n_prompts} C=1 benchmark workloads"
    else:
        c1_meta = "C=1 single-stream decode"

    # ── KPI 2: CONCURRENCY SCALING ──
    conc_rows = [r for r in (metrics.get("concurrency") or []) if isinstance(r, dict) and r.get("agg_tok_s") is not None]
    conc_rows.sort(key=lambda r: int(r.get("concurrency") or 0))
    peak_c = _pick_peak_conc(metrics)
    c2_val = peak_c["agg_tok_s"] if peak_c else None
    if peak_c:
        base_c1 = c1.get("pooled_tok_s") or c1_val or (conc_rows[0]["agg_tok_s"] if conc_rows and int(conc_rows[0].get("concurrency") or 0) == 1 else None)
        scale_txt = f" · {float(peak_c['agg_tok_s']) / float(base_c1):.2f}× vs C=1" if (base_c1 and float(base_c1) > 0) else ""
        c2_sub = f"C=1 → C={peak_c['concurrency']} agg{scale_txt}"
        pts_meta = _select_plot_points(conc_rows, max_pts=4)
        pu_trail = " → ".join(
            _fmt(
                p.get("per_user_tok_s") if p.get("per_user_tok_s") is not None else float(p["agg_tok_s"]) / max(1, int(p["concurrency"])),
                1,
            )
            for p in pts_meta
        )
        c2_meta = f"Per-user: {pu_trail} tok/s"
    else:
        c2_sub = "Concurrency sweep not in receipt"
        c2_meta = f"Max slots: {cfg['max_slots']}" if cfg.get("max_slots") else "Single-stream C=1 receipt"

    # ── KPI 3: COLD / WARM PREFILL (honors actual_tokens_label when present) ──
    lc_rows = _pick_lc_sorted(metrics)
    hi_lc = lc_rows[-1] if lc_rows else None
    if hi_lc:
        lc_lbl = str(hi_lc.get("actual_tokens_label") or hi_lc.get("label") or f"{int(round(int(hi_lc.get('target_tokens') or 0) / 1024))}K")
        pf_tps = hi_lc.get("cold_prefill_tok_s")
        pf_ttft = hi_lc.get("cold_ttft_s")
        warm_ttft = hi_lc.get("warm_ttft_s")
        dec_warm = hi_lc.get("warm_decode_tok_s")
        dec_cold = hi_lc.get("cold_decode_tok_s")
        if pf_tps is not None:
            c3_hero, c3_unit = _fmt(pf_tps, 0), "tok/s"
        elif pf_ttft is not None:
            c3_hero, c3_unit = _fmt(pf_ttft, 2), "s TTFT"
        else:
            c3_hero, c3_unit = "—", ""
        c3_sub = f"@ {lc_lbl} cold" + (f" · {_fmt(pf_ttft, 2)} s TTFT" if pf_ttft is not None else "")
        meta_bits: list[str] = []
        if warm_ttft is not None:
            meta_bits.append(f"Warm TTFT: {_fmt(warm_ttft, 2)} s")
        dec_val = dec_warm if dec_warm is not None else dec_cold
        if dec_val is not None and len(meta_bits) < 2:
            meta_bits.append(f"Decode: {_fmt(dec_val, 1)} tok/s")
        c3_meta = " · ".join(meta_bits) if meta_bits else f"{_fmt(hi_lc.get('prompt_tokens'), 0)} prompt tokens"
    else:
        c3_hero, c3_unit = "—", ""
        c3_sub = "Long-context sweep not in receipt"
        c3_meta = f"Max context: {_fmt(cfg.get('max_context'), 0)} tok" if cfg.get("max_context") else "Short-context receipt"

    # ── Workload Bars (pure magenta token ramp — strictly C=1, NO B=32) ──
    bars: list[tuple[str, float, str]] = []
    if c1.get("pooled_tok_s") is not None:
        bars.append(("C=1 Pooled", float(c1["pooled_tok_s"]), C_MAG_4))
    if c1.get("code_tok_s") is not None:
        bars.append(("C=1 Code", float(c1["code_tok_s"]), C_MAG_3))
    if c1.get("math_tok_s") is not None:
        bars.append(("C=1 Math", float(c1["math_tok_s"]), C_MAG_2))
    if c1.get("prose_tok_s") is not None:
        bars.append(("C=1 Prose", float(c1["prose_tok_s"]), C_MAG_1))

    # ── Capability-Gated Feature Pills (inside Direction D Split header) ──
    feat_pills: list[tuple[str, str, str]] = []
    if cfg.get("pingpong"):
        feat_pills.append(("2-MB PP", C_INK1, C_LINE2))
    if isinstance(feats.get("engram_layers"), list) and feats["engram_layers"]:
        eng_str = "+".join(f"L{int(x)}" for x in feats["engram_layers"][:3])
        feat_pills.append((f"Engram {eng_str}", C_GREEN_T, "rgba(180,240,78,0.45)"))
    if ta["worker_mode"] == "TP=2":
        feat_pills.append(("TP=2 I/2", C_VIOLET_2_T, "rgba(196,181,253,0.48)"))
    elif ta["worker_mode"]:
        feat_pills.append((ta["worker_mode"], C_VIOLET_2_T, "rgba(196,181,253,0.48)"))
    if feats.get("ced_boundary") and len(feat_pills) < 3:
        feat_pills.append((f"CED L{int(feats['ced_boundary'])}", C_MAG_4, "rgba(255,111,185,0.45)"))

    # ── Verification Seal (with Gate 5 Roofline & SIM-cap checks) ──
    p_status = str(parity.get("status") or "unverified").lower()
    p_matched = parity.get("matched")
    p_shas = len(parity.get("sha256_map") or {})
    swap_mb = mem.get("swap_mb")
    swap_note = " · 0 MB swap" if (swap_mb is not None and float(swap_mb) == 0.0) else ""

    rf_suffix = ""
    rf_status = None
    if roofline:
        rf_status = str(roofline.get("status") or "pass").lower()
        rf_bits: list[str] = []
        if roofline.get("dram_efficiency_pct") is not None:
            rf_bits.append(f"{round(float(roofline['dram_efficiency_pct']))}% DRAM")
        if roofline.get("parity_tax_pct") is not None:
            rf_bits.append(f"{float(roofline['parity_tax_pct']):.1f}% PARITY TAX")
        if rf_bits:
            rf_suffix = " · " + " · ".join(rf_bits)

    if sim_cap_violations:
        v0 = sim_cap_violations[0]
        seal_text = f"✕  SIM CAP EXCEEDED · {v0['measured_gib']:.1f} > {v0['cap_gib']:.1f}G"
        seal_fg, seal_bg, seal_bd = C_FAULT, "rgba(255,93,90,0.15)", "rgba(255,93,90,0.60)"
    elif rf_status == "fail":
        seal_text = f"✕ GATE 5 FAIL{rf_suffix}"
        seal_fg, seal_bg, seal_bd = C_FAULT, "rgba(255,93,90,0.14)", "rgba(255,93,90,0.55)"
    elif p_status == "exact":
        if p_matched and rf_suffix:
            base_seal = f"✓  EXACT {p_matched}"
        elif p_matched:
            cand = f"✓  100% EXACT · SHA-256 {p_matched}{swap_note}"
            base_seal = f"✓  EXACT · SHA-256 {p_matched}" if len(cand) > 44 else f"✓  100% EXACT · SHA-256 {p_matched}"
        else:
            base_seal = "✓  100% EXACT · SHA-256"
        seal_text = base_seal + (rf_suffix if rf_suffix else swap_note)
        seal_fg, seal_bg, seal_bd = (
            (C_WARN, "rgba(242,194,48,0.13)", "rgba(242,194,48,0.52)")
            if rf_status == "warn"
            else (C_GREEN_T, "rgba(118,167,19,0.12)", "rgba(180,240,78,0.55)")
        )
    elif p_status == "verified":
        is_sim_gpu = any(n.get("role") == "coordinator" and isinstance(n.get("simulated"), dict) for n in nodes)
        if is_sim_gpu:
            base_seal = f"●  SIM CAP · {p_shas} SHA-256" if p_shas else "●  SIM CAP RECEIPT"
        else:
            base_seal = f"✓  EXACT · {p_shas} SHA-256" if p_shas else "✓  EXACT RECEIPT"
        seal_text = base_seal + (rf_suffix if rf_suffix else swap_note)
        seal_fg, seal_bg, seal_bd = C_CYAN, "rgba(95,215,230,0.12)", "rgba(95,215,230,0.48)"
    elif p_status == "partial":
        seal_text = f"◐  PARTIAL PARITY · {p_matched or f'{p_shas} SHAs'}" + (rf_suffix if rf_suffix else swap_note)
        seal_fg, seal_bg, seal_bd = C_WARN, "rgba(242,194,48,0.13)", "rgba(242,194,48,0.48)"
    else:
        seal_text = "●  MEASURED RECEIPT" + (rf_suffix if rf_suffix else swap_note)
        seal_fg, seal_bg, seal_bd = C_INK2, C_RAISED, C_LINE2

    seal_text = _trunc(seal_text, 44)
    seal_w = max(230.0, min(390.0, _approx_px(seal_text, 12.0, 0.63) + 34.0))
    seal_x = 1160.0 - seal_w

    # ── Assemble Pure SVG ──
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CARD_W}" height="{CARD_H}" viewBox="0 0 {CARD_W} {CARD_H}" role="img" aria-label="{_esc(model_name)} HybridAFD Benchmark Card">',
        "<defs>",
        '  <radialGradient id="gl" cx="0.06" cy="0.02" r="0.65"><stop offset="0" stop-color="#76A713" stop-opacity="0.14"/><stop offset="1" stop-color="#76A713" stop-opacity="0"/></radialGradient>',
        '  <radialGradient id="gr" cx="0.96" cy="0.02" r="0.65"><stop offset="0" stop-color="#7D77F2" stop-opacity="0.14"/><stop offset="1" stop-color="#7D77F2" stop-opacity="0"/></radialGradient>',
        '  <linearGradient id="magArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FF6FB9" stop-opacity="0.34"/><stop offset="1" stop-color="#DB43A3" stop-opacity="0.02"/></linearGradient>',
        '  <linearGradient id="cyanArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#5FD7E6" stop-opacity="0.28"/><stop offset="1" stop-color="#5FD7E6" stop-opacity="0.02"/></linearGradient>',
        "</defs>",
        f'<rect width="{CARD_W}" height="{CARD_H}" fill="{C_PLANE}"/>',
        f'<rect width="{CARD_W}" height="{CARD_H}" fill="url(#gl)"/>',
        f'<rect width="{CARD_W}" height="{CARD_H}" fill="url(#gr)"/>',
        f'<rect x="20" y="20" width="1160" height="635" rx="6" fill="{C_PANEL}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<path d="M20 34 V20 H34 M1166 20 H1180 V34 M20 641 V655 H34 M1166 655 H1180 V641" fill="none" stroke="{C_LINE2}" stroke-width="1.5"/>',
        '<svg x="38" y="34" width="31" height="24" viewBox="0 0 36 28">',
        f'  <rect x="2.5" y="3.5" width="8.5" height="9" rx="1.2" fill="none" stroke="{C_GREEN_T}" stroke-width="2.0"/>',
        f'  <rect x="2.5" y="15.5" width="8.5" height="9" rx="1.2" fill="none" stroke="{C_CYAN}" stroke-width="2.0"/>',
        f'  <path d="M12.5 11 H17.5 M12.5 17 H17.5" stroke="{C_WIRE_T}" stroke-width="2.1" stroke-linecap="round"/>',
        f'  <rect x="19" y="3.5" width="14.5" height="21" rx="2.0" fill="none" stroke="{C_VIOLET_T}" stroke-width="2.0"/>',
        f'  <rect x="22.5" y="19.5" width="4.5" height="1.8" rx="0.9" fill="{C_VIOLET_T}"/>',
        f'  <circle cx="30" cy="20.4" r="1.1" fill="{C_VIOLET_T}"/>',
        "</svg>",
        f'<text x="78" y="51" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="16" font-weight="700" letter-spacing="0.6">HybridAFD</text>',
    ]

    # Single-line non-redundant top-right pills (Date, SIM disclosure, Power/Clock only — never wraps!)
    rx_cursor = 1160.0
    if date_str:
        p_svg, pw = _pill_svg(rx_cursor, 35, date_str, fg=C_INK3, border=C_LINE, bg=C_SCREEN, font_size=10.4, height=21.0, align_right=True)
        parts.append(p_svg)
        rx_cursor -= pw + 6.0
    for sim_badge in ta["sim_pills"]:
        p_svg, pw = _pill_svg(
            rx_cursor, 35, _trunc(sim_badge, 24),
            fg=C_WARN, border="rgba(242,194,48,0.60)", bg="rgba(242,194,48,0.14)",
            font_size=10.4, height=21.0, align_right=True,
        )
        parts.append(p_svg)
        rx_cursor -= pw + 6.0
    pwr_badge = _format_gpu_power_clock_badge(nodes, rig, metrics)
    if pwr_badge is not None:
        pwr_txt, pwr_capped = pwr_badge
        pwr_fg = C_WARN if pwr_capped else C_GREEN_T
        pwr_bd = "rgba(242,194,48,0.58)" if pwr_capped else "rgba(180,240,78,0.40)"
        pwr_bg = "rgba(242,194,48,0.13)" if pwr_capped else "rgba(118,167,19,0.10)"
        p_svg, pw = _pill_svg(
            rx_cursor, 35, _trunc(pwr_txt, 28),
            fg=pwr_fg, border=pwr_bd, bg=pwr_bg,
            font_size=10.4, height=21.0, align_right=True,
        )
        if rx_cursor - pw >= 260.0:
            parts.append(p_svg)

    # Row 2: Model Headline + Quant + Drafter (left) & Quiet Model Spec (right)
    # Dynamically scale headline font & advance pill_x cleanly so long names (e.g. Nemotron-3-Super) never overlap!
    h_font = 34.0 if len(model_name) <= 22 else (30.0 if len(model_name) <= 28 else 27.0)
    parts.append(
        f'<text x="40" y="90" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="{h_font:.0f}" font-weight="700" letter-spacing="0.3">{_esc(model_name)}</text>'
    )
    pill_x = 40.0 + _approx_px(model_name, h_font, 0.59) + 18.0
    if quant:
        p_svg, pw = _pill_svg(pill_x, 68, _trunc(quant, 26), fg=C_GREEN_T, border="rgba(180,240,78,0.45)", bg="rgba(118,167,19,0.14)", font_size=11.0, height=23.0)
        if pill_x + pw <= 1155.0:
            parts.append(p_svg)
            pill_x += pw + 7.0
    if drafter_pill and pill_x < 1030.0:
        p_svg, pw = _pill_svg(pill_x, 68, _trunc(drafter_pill, 22), fg=C_MAG_4, border="rgba(255,111,185,0.48)", bg="rgba(219,67,163,0.14)", font_size=11.0, height=23.0)
        if pill_x + pw <= 1155.0:
            parts.append(p_svg)
            pill_x += pw + 7.0
    if spec_line and (1160.0 - _approx_px(spec_line, 11.0, 0.62) >= pill_x + 14.0):
        parts.append(
            f'<text x="1160" y="84" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="11">{_esc(spec_line)}</text>'
        )

    # Row 3: Bold Hardware-First Sub-Headline + Lighter-Weight Muted Network Links (width-guarded to x<=1155)
    full_rig_title = f"{ta['hw_coord_txt']} + {ta['hw_worker_txt']}" if ta["hw_worker_txt"] else ta["hw_coord_txt"]
    hw_c_disp = ta["hw_coord_txt"]
    hw_w_disp = ta["hw_worker_txt"]
    hw_l_disp = ta["hw_links_txt"]
    hw_font = 15.0
    est_hw_w = _approx_px(hw_c_disp, hw_font, 0.57) + (_approx_px("  +  " + hw_w_disp, hw_font, 0.57) if hw_w_disp else 0.0) + (_approx_px("   ·   " + hw_l_disp, 11.5, 0.61) if hw_l_disp else 0.0)
    if est_hw_w > 1110.0:
        hw_font = 13.5
        hw_c_disp = _trunc(hw_c_disp, 46)
        hw_w_disp = _trunc(hw_w_disp, 46)
        hw_l_disp = _trunc(hw_l_disp, 42)
    hw_spans = [f'<tspan fill="{C_GREEN_T}">{_esc(hw_c_disp)}</tspan>']
    if hw_w_disp:
        hw_spans.append(f'<tspan fill="{C_INK3}" font-weight="400">  +  </tspan>')
        hw_spans.append(f'<tspan fill="{C_VIOLET_T}">{_esc(hw_w_disp)}</tspan>')
    if hw_l_disp:
        hw_spans.append(f'<tspan fill="{C_INK3}" font-weight="400">   ·   </tspan>')
        hw_spans.append(f'<tspan fill="{C_INK2}" font-family="{FONT_MONO}" font-size="11.5" font-weight="400">{_esc(hw_l_disp)}</tspan>')
    parts.append(
        f'<text x="40" y="115" font-family="{FONT_UI}" font-size="{hw_font:.1f}" font-weight="700">'
        f'<title>{_esc(full_rig_title)}</title>{"".join(hw_spans)}</text>'
        f'<line x1="40" y1="127" x2="1160" y2="127" stroke="{C_LINE}" stroke-width="1"/>'
    )

    # ── 3 Hero KPI Boxes (y=137..262, h=125) ──
    kpi_specs = [
        (40, C_MAG_4, c1_title, _fmt(c1_val, 1) if c1_val is not None else "—", "tok/s" if c1_val is not None else "", c1_sub, c1_meta),
        (418, C_MAG_3, "CONCURRENCY SCALING", _fmt(c2_val, 1) if c2_val is not None else "—", "tok/s" if c2_val is not None else "", c2_sub, c2_meta),
        (796, C_CYAN, "COLD / WARM PREFILL", c3_hero, c3_unit, c3_sub, c3_meta),
    ]
    for bx, accent, k_title, k_val, k_unit, k_sub, k_meta in kpi_specs:
        parts.append(
            f'<rect x="{bx}" y="137" width="364" height="125" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
            f'<rect x="{bx}" y="137" width="364" height="3" rx="1.5" fill="{accent}"/>'
            f'<text x="{bx + 18}" y="161" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.5">{_esc(k_title)}</text>'
            f'<text x="{bx + 18}" y="209" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="43" font-weight="700">{_esc(k_val)}'
            + (f'<tspan dx="8" fill="{accent}" font-family="{FONT_LAB}" font-size="17" font-weight="700" letter-spacing="1">{_esc(k_unit)}</tspan>' if k_unit else "")
            + "</text>"
            f'<text x="{bx + 18}" y="232" fill="{C_INK2}" font-family="{FONT_UI}" font-size="12" font-weight="600">{_esc(_trunc(k_sub, 44))}</text>'
            f'<text x="{bx + 18}" y="250" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.5">{_esc(_trunc(k_meta, 48))}</text>'
        )

    # ── 50/50 Split Middle Band (y=274..454, h=180) ──
    if len(conc_rows) >= 2:
        parts.append(_render_workload_bars(bars[:5], x=40, y=274, w=552, h=180))
        parts.append(_render_concurrency_chart(conc_rows, x=608, y=274, w=552, h=180))
    elif len(lc_rows) >= 2:
        parts.append(_render_workload_bars(bars[:5], x=40, y=274, w=552, h=180))
        parts.append(_render_long_context_chart(lc_rows, x=608, y=274, w=552, h=180))
    else:
        parts.append(_render_workload_bars(bars[:5], x=40, y=274, w=1120, h=180))

    # ── 50/50 Direction D + V1 Blueprint Band (y=466..568, h=102) ──
    parts.append(_render_direction_d_split_box(topo, ta, node_colors, feat_pills, x=40.0, y=466.0, w=552.0, h=102.0))
    parts.append(_render_cluster_fabric_graph_box(topo, ta, node_colors, sim_disclosure, x=608.0, y=466.0, w=552.0, h=102.0))

    # ── Footer Memory Ceiling Gauge Bars (standard h=46 or Stacked Twin-Tier h=46) + SWAP + Seal ──
    mem_nodes = [mn for mn in (mem.get("nodes") or []) if isinstance(mn, dict) and mn.get("used_gib") is not None]
    avail_w = max(200.0, seal_x - 40.0 - 16.0)
    swap_box_w = 104.0 if swap_mb is not None else 0.0
    gap = 9.0
    nodes_budget = avail_w - (swap_box_w + gap if swap_box_w > 0 else 0.0)
    max_mem_boxes = 4 if (len(mem_nodes) >= 4 and nodes_budget >= 580.0) else 3
    shown_mem = mem_nodes[:max_mem_boxes]
    extra_mem_cnt = len(mem_nodes) - len(shown_mem)
    mx = 40.0
    if shown_mem:
        def _has_twin(mn_item: dict[str, Any]) -> bool:
            ct = mn_item.get("capacity_tiers")
            return isinstance(ct, list) and len(ct) == 2

        weights = [1.38 if _has_twin(mn_item) else 1.0 for mn_item in shown_mem]
        total_wt = sum(weights) or 1.0
        usable_w = max(200.0, nodes_budget - gap * max(0, len(shown_mem) - 1))
        box_widths = [max(125.0, min(320.0, usable_w * (wt / total_wt))) for wt in weights]
        w_sum = sum(box_widths)
        if w_sum > usable_w:
            scale_w = usable_w / w_sum
            box_widths = [bw * scale_w for bw in box_widths]

        for idx, mn in enumerate(shown_mem):
            each_w = box_widths[idx]
            nid = str(mn.get("node_id") or "")
            node_sim = node_sim_by_id.get(nid)
            used = float(mn["used_gib"])
            peak = float(mn["peak_gib"]) if mn.get("peak_gib") is not None else used
            lbl = _short_node_label(str(mn.get("label") or nid or f"Node {idx}"))
            if extra_mem_cnt > 0 and idx == len(shown_mem) - 1:
                lbl = f"{_trunc(lbl, 9)} +{extra_mem_cnt}"
            if nid in node_colors:
                _, accent = node_colors[nid]
            else:
                accent = C_VIOLET_T if mn.get("kind") == "metal" else (C_CYAN if idx == 1 else C_GREEN_T)

            if _has_twin(mn):
                # Stacked Twin-Tier Micro-Bars (256G + 512G Mac Studio)
                t0, t1 = mn["capacity_tiers"][0], mn["capacity_tiers"][1]
                lbl0 = str(t0.get("label") or "256G")
                lbl1 = str(t1.get("label") or "512G")
                cap0 = max(1.0, float(t0.get("cap_gib") or t0.get("total_gib") or 215.0))
                cap1 = max(1.0, float(t1.get("cap_gib") or t1.get("total_gib") or 440.0))
                measured_twin = peak
                over0 = measured_twin > cap0
                frac0 = max(0.0, min(1.0, measured_twin / cap0))
                frac1 = max(0.0, min(1.0, measured_twin / cap1))
                pct0 = int(round((measured_twin / cap0) * 100.0))
                pct1 = int(round((measured_twin / cap1) * 100.0))
                tag0_col = C_FAULT if over0 else C_GREEN_T
                bar0_col = C_FAULT if over0 else (C_WARN if frac0 >= 0.95 else C_VIOLET_T)
                stat0_txt = f"{pct0}% / {cap0:.0f}G"
                stat1_txt = f"{pct1}% / {cap1:.0f}G"
                tag_w = 34.0
                stat_w = 66.0 if each_w >= 210 else 58.0
                trk_x = mx + 10.0 + tag_w
                trk_w = max(36.0, each_w - 20.0 - tag_w - stat_w)
                f0_w = max(3.0, frac0 * trk_w)
                f1_w = max(3.0, frac1 * trk_w)
                parts.append(
                    f'<rect x="{mx:.1f}" y="580" width="{each_w:.1f}" height="46" rx="4" fill="{C_SCREEN}" stroke="{C_FAULT if over0 else C_LINE}" stroke-width="1"/>'
                    f'<text x="{mx + 10:.1f}" y="593" fill="{C_VIOLET_T}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{_esc(lbl)}</text>'
                    f'<text x="{mx + each_w - 10:.1f}" y="593" text-anchor="end" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="9.5">{_esc(_fmt(measured_twin, 1))} GiB wired</text>'
                    f'<text x="{mx + 10:.1f}" y="606.5" fill="{tag0_col}" font-family="{FONT_MONO}" font-size="9" font-weight="700">{_esc(lbl0)}</text>'
                    f'<rect x="{trk_x:.1f}" y="599.5" width="{trk_w:.1f}" height="6" rx="2" fill="rgba(255,255,255,0.08)"/>'
                    f'<rect x="{trk_x:.1f}" y="599.5" width="{f0_w:.1f}" height="6" rx="2" fill="{bar0_col}"/>'
                    f'<text x="{mx + each_w - 10:.1f}" y="606.5" text-anchor="end" fill="{C_FAULT if over0 else C_INK2}" font-family="{FONT_MONO}" font-size="9">{_esc(stat0_txt)}</text>'
                    f'<text x="{mx + 10:.1f}" y="619.5" fill="{C_CYAN}" font-family="{FONT_MONO}" font-size="9" font-weight="700">{_esc(lbl1)}</text>'
                    f'<rect x="{trk_x:.1f}" y="612.5" width="{trk_w:.1f}" height="6" rx="2" fill="rgba(255,255,255,0.08)"/>'
                    f'<rect x="{trk_x:.1f}" y="612.5" width="{f1_w:.1f}" height="6" rx="2" fill="{C_CYAN}" fill-opacity="0.82"/>'
                    f'<text x="{mx + each_w - 10:.1f}" y="619.5" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9">{_esc(stat1_txt)}</text>'
                )
            else:
                sim_cap = float(node_sim["cap_gib"]) if (isinstance(node_sim, dict) and node_sim.get("cap_gib") is not None) else None
                cap = sim_cap if sim_cap is not None else float(mn.get("limit_gib") or mn.get("total_gib") or max(1.0, used * 1.2))
                measured_for_bar = peak if sim_cap is not None else used
                frac = max(0.0, min(1.0, measured_for_bar / max(1e-6, cap)))
                over_sim_cap = sim_cap is not None and measured_for_bar > sim_cap
                bar_col = C_FAULT if over_sim_cap else (C_WARN if frac >= 0.95 else accent)
                bar_inner_w = each_w - 24.0
                fill_w = max(3.0, frac * bar_inner_w)
                cap_str = f"{cap:.1f}" if (sim_cap is not None and abs(cap - round(cap)) > 0.01) else _fmt(cap, 0)
                val_txt = f"{_fmt(measured_for_bar, 1)} / {cap_str} GiB"
                val_px = _approx_px(val_txt, 10.2, 0.62)
                if each_w - 24.0 - val_px < 72.0:
                    val_txt = f"{_fmt(measured_for_bar, 1)}/{cap_str}G"
                    val_px = _approx_px(val_txt, 10.0, 0.62)
                max_lbl_px = max(36.0, each_w - 24.0 - val_px - 10.0)
                max_lbl_chars = max(5, int(max_lbl_px / (10.8 * 0.63)))
                if len(lbl) > max_lbl_chars and "DGX Spark" in lbl:
                    lbl = lbl.replace("DGX Spark", "Spark")
                lbl_disp = _trunc(lbl, max_lbl_chars)
                parts.append(
                    f'<rect x="{mx:.1f}" y="580" width="{each_w:.1f}" height="46" rx="4" fill="{C_SCREEN}" stroke="{C_FAULT if over_sim_cap else C_LINE}" stroke-width="1"/>'
                    f'<text x="{mx + 12:.1f}" y="598" fill="{accent}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">{_esc(lbl_disp)}</text>'
                    f'<text x="{mx + each_w - 12:.1f}" y="598" text-anchor="end" fill="{C_FAULT if over_sim_cap else C_INK2}" font-family="{FONT_MONO}" font-size="10.0">{_esc(val_txt)}</text>'
                    f'<rect x="{mx + 12:.1f}" y="608" width="{bar_inner_w:.1f}" height="6" rx="2" fill="rgba(255,255,255,0.08)"/>'
                    f'<rect x="{mx + 12:.1f}" y="608" width="{fill_w:.1f}" height="6" rx="2" fill="{bar_col}"/>'
                )
            mx += each_w + gap

    if swap_mb is not None and mx + swap_box_w <= seal_x - 10:
        swap_col = C_FAULT if float(swap_mb) > 0 else C_GREEN_T
        swap_title = "MAC SWAP" if any(n.get("kind") == "metal" for n in nodes) else "HOST SWAP"
        parts.append(
            f'<rect x="{mx:.1f}" y="580" width="{swap_box_w:.1f}" height="46" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
            f'<text x="{mx + swap_box_w / 2:.1f}" y="599" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10" font-weight="700" letter-spacing="1.2">{swap_title}</text>'
            f'<text x="{mx + swap_box_w / 2:.1f}" y="617" text-anchor="middle" fill="{swap_col}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{_esc(_fmt(swap_mb, 2))} MB</text>'
        )

    # ── Bottom-Right Verification Seal ──
    parts.append(
        f'<rect x="{seal_x:.1f}" y="583" width="{seal_w:.1f}" height="40" rx="4" fill="{seal_bg}" stroke="{seal_bd}" stroke-width="1.2"/>'
        f'<text x="{seal_x + seal_w / 2:.1f}" y="608" text-anchor="middle" fill="{seal_fg}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{_esc(seal_text)}</text>'
    )

    # ── Footer Attribution Strip (matches promo cards) ──
    parts.append(
        f'<line x1="40" y1="632" x2="1160" y2="632" stroke="{C_LINE}" stroke-width="1"/>'
        f'<text x="40" y="646" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.5">HybridAFD · Attention-FFN Disaggregation · Gate 5 Certified Receipt</text>'
        f'<text x="1160" y="646" text-anchor="end" fill="{C_CYAN}" font-family="{FONT_MONO}" font-size="11.2" font-weight="600">{_esc(f"{REPO_URL}  ·  {HANDLE}")}</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_fabric_svg(run: dict[str, Any]) -> str:
    """Render a standalone, compact pure-SVG Cluster Fabric Graph (`564x114`) for a receipt."""
    clean_run = schema_mod.sanitize_ips(run)
    topo = clean_run.get("topology") or {}
    nodes = [n for n in (topo.get("nodes") or []) if isinstance(n, dict)]
    rig = clean_run.get("rig") or {}
    node_colors = _node_silicon_colors(nodes)
    ta = _analyze_topology(clean_run)

    primary_sim: dict[str, Any] | None = (
        rig.get("simulated") if isinstance(rig.get("simulated"), dict) else None
    )
    sim_disclosure: str | None = None
    if primary_sim:
        sim_tgt = str(primary_sim.get("target") or "target")
        sim_host = str(primary_sim.get("host_device") or "")
        sim_cap = primary_sim.get("cap_gib")
        disc_parts = [f"simulated {sim_tgt}:"]
        if sim_host:
            disc_parts.append(sim_host)
        if sim_cap is not None:
            disc_parts.append(f"capped at {float(sim_cap):g} GiB")
        sim_disclosure = " ".join(disc_parts)

    title = str(rig.get("short_name") or rig.get("name") or "Cluster Fabric Graph")
    inner = _render_cluster_fabric_graph_box(
        topo,
        ta,
        node_colors,
        sim_disclosure,
        x=6.0,
        y=6.0,
        w=552.0,
        h=102.0,
    )
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="564" height="114" viewBox="0 0 564 114" role="img" aria-label="{_esc(title)} Cluster Fabric Graph">',
        f'<rect width="564" height="114" rx="6" fill="{C_PLANE}"/>',
        inner,
        "</svg>",
    ]) + "\n"
