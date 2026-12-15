#!/usr/bin/env python3
"""Pure-Python stdlib HybridAFD Benchmark Summary Card SVG generator (1200x675).

Visual architecture (Blueprint + Hardware-Semantic Color Contract):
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
  Verification Seal (with empirical roofline & SIM-cap enforcement).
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
REPO_ROOT = DASH_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(DASH_ROOT) not in sys.path:
    sys.path.insert(0, str(DASH_ROOT))

import schema as schema_mod  # noqa: E402
from cli.palette import (  # noqa: E402
    C_CYAN,
    C_CYAN_FILL,
    C_FAULT,
    C_GREEN,
    C_GREEN_T,
    C_GRID,
    C_INK1,
    C_INK2,
    C_INK3,
    C_INK4,
    C_LINE,
    C_LINE2,
    C_MAG_1,
    C_MAG_2,
    C_MAG_3,
    C_MAG_4,
    C_MAG_5,
    C_PANEL,
    C_PLANE,
    C_RAISED,
    C_SCREEN,
    C_VIOLET,
    C_VIOLET_2,
    C_VIOLET_2_T,
    C_VIOLET_T,
    C_WARN,
    C_WIRE_T,
)

CARD_W = 1200
CARD_H = 675
REPO_URL = "github.com/swbiggart/HybridAFD"
HANDLE = "@woolsey"

FONT_FIG = "'DIN Alternate','Bahnschrift','Roboto Condensed','Arial Narrow',system-ui,-apple-system,sans-serif"
FONT_LAB = "'DIN Condensed','DIN Alternate','Bahnschrift','Arial Narrow',system-ui,-apple-system,sans-serif"
FONT_UI = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
FONT_MONO = "ui-monospace,'SF Mono',SFMono-Regular,Menlo,Consolas,monospace"


def _esc(val: Any) -> str:
    return xml_escape(str(val if val is not None else ""), {'"': "&quot;", "'": "&#39;"})


def _trunc(text: str, max_chars: int) -> str:
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    return s[: max(1, max_chars - 1)].rstrip() + "…"


def _no_ellipsis(text: str, max_chars: int | None = None) -> str:
    """Clean display text with strictly zero ellipsis (`…` or `...`) and word-safe trimming."""
    s = str(text or "").replace("…", "").replace("...", "")
    s = re.sub(r"\s+", " ", s).strip()
    if max_chars is not None and len(s) > max_chars:
        cut = s[:max_chars]
        # Prefer trimming at a word boundary so we never slice mid-word or leave dangling '(' / '='
        if max_chars < len(s) and s[max_chars] not in " ·/-:,)":
            ws = cut.rfind(" ")
            if ws >= max(6, int(max_chars * 0.55)):
                cut = cut[:ws]
        # Drop any unclosed trailing '(' fragment
        if cut.count("(") > cut.count(")"):
            lp = cut.rfind("(")
            if lp >= 4:
                cut = cut[:lp]
        cut = cut.rstrip(" -·:/,(=+")
        return cut or s[:max_chars].rstrip(" -·:/,(=+")
    return s


def _sandwich_label(text: str) -> str:
    """Normalize public card titles/badges/labels to 'Sandwich' (never 'Knapsack')."""
    s = str(text or "")
    s = re.sub(r"\bknapsack\s+sandwich\b", "Sandwich", s, flags=re.IGNORECASE)
    s = re.sub(r"knapsacks?", "Sandwich", s, flags=re.IGNORECASE)
    return s


def _wilson_ci95_pct(passed: int, n: int) -> tuple[float, float, float]:
    """Return (lo_pct, hi_pct, half_width_pp) for a 95% Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = max(0.0, min(1.0, float(passed) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return lo, hi, half * 100.0


_BENCH_DISPLAY_NAMES: dict[str, str] = {
    "ifeval": "IFEval",
    "gsm8k": "GSM8K",
    "humaneval_plus": "HumanEval+",
    "humaneval+": "HumanEval+",
    "mbpp_plus": "MBPP+",
    "mbpp+": "MBPP+",
    "mmlu": "MMLU",
    "mmlu_pro": "MMLU-Pro",
    "gpqa": "GPQA",
    "math500": "MATH-500",
    "livecodebench": "LCB",
    "lcb": "LCB",
}


def _bench_display_name(key: str) -> str:
    low = str(key or "").strip().lower()
    if low in _BENCH_DISPLAY_NAMES:
        return _BENCH_DISPLAY_NAMES[low]
    return _no_ellipsis(str(key).replace("_", " ").title())


def _extract_fidelity(run: dict[str, Any]) -> dict[str, Any] | None:
    """Return non-empty metrics.fidelity dict if it carries KL or Stage 2 data, else None."""
    mt = run.get("metrics") if isinstance(run.get("metrics"), dict) else {}
    fid = mt.get("fidelity")
    if not isinstance(fid, dict) or not fid:
        return None
    has_kl = isinstance(fid.get("kl"), dict) and fid["kl"].get("mean_kl") is not None
    has_s2 = isinstance(fid.get("stage2"), dict) and isinstance(fid["stage2"].get("benchmarks"), dict) and bool(fid["stage2"]["benchmarks"])
    if not has_kl and not has_s2:
        return None
    return fid


def _fidelity_is_reference(fid: dict[str, Any]) -> bool:
    kl = fid.get("kl") if isinstance(fid.get("kl"), dict) else {}
    st2 = fid.get("stage2") if isinstance(fid.get("stage2"), dict) else {}
    return kl.get("is_reference") is True or st2.get("is_reference") is True


def _fmt_p_val(val: float, *, compact: bool = False) -> str:
    """Format a p-value without rounding tiny non-zero probabilities down to 0.000."""
    if val > 0.0 and val < 0.001:
        return "<0.001"
    if compact and val >= 0.01:
        return f"{val:.2f}"
    return f"{val:.3f}"


def _fidelity_min_p(st2: dict[str, Any]) -> tuple[float | None, bool]:
    """Return (min_p, is_holm_adjusted). Never mislabel raw mcnemar_p as Holm-adjusted."""
    benches = st2.get("benchmarks") if isinstance(st2.get("benchmarks"), dict) else {}
    holm_vals: list[float] = []
    raw_vals: list[float] = []
    raw_only = False
    for b in benches.values():
        if not isinstance(b, dict):
            continue
        hp = b.get("holm_p") if b.get("holm_p") is not None else b.get("mcnemar_holm_p")
        if hp is not None:
            holm_vals.append(float(hp))
        elif b.get("mcnemar_p") is not None:
            raw_vals.append(float(b["mcnemar_p"]))
            raw_only = True
    if raw_only:
        return min(holm_vals + raw_vals), False
    if holm_vals:
        if st2.get("min_holm_p") is not None:
            return float(st2["min_holm_p"]), True
        return min(holm_vals), True
    if st2.get("min_holm_p") is not None:
        return float(st2["min_holm_p"]), True
    return None, False


def _fidelity_min_holm_p(st2: dict[str, Any]) -> float | None:
    p, _ = _fidelity_min_p(st2)
    return p


def _fmt_signed_pp(val: float, dec: int = 1) -> str:
    if abs(val) < 1e-9:
        return f"+{0.0:.{dec}f}"
    if val > 0.0:
        return f"+{val:.{dec}f}"
    return f"−{abs(val):.{dec}f}"


def _delta_color(delta_pp: float) -> str:
    if delta_pp >= 0.0:
        return C_GREEN_T
    if delta_pp <= -2.5:
        return C_WARN
    return C_INK2


def _render_inline_fidelity_strip(fid: dict[str, Any], *, x: float = 40.0, y: float = 255.0, w: float = 1120.0, h: float = 46.0) -> str:
    """Render Option 1 compact 46px inline fidelity strip (KL+Stage2, KL-only, Stage2-only, or BF16-ref)."""
    kl = fid.get("kl") if isinstance(fid.get("kl"), dict) else None
    st2 = fid.get("stage2") if isinstance(fid.get("stage2"), dict) else None
    benches = st2.get("benchmarks") if (st2 and isinstance(st2.get("benchmarks"), dict) and st2["benchmarks"]) else None
    is_ref = _fidelity_is_reference(fid)
    min_p, min_p_is_holm = _fidelity_min_p(st2) if st2 else (None, False)
    s2_verdict = str((st2 or {}).get("verdict") or "").strip().lower()
    ref_raw = str((kl or {}).get("reference_label") or (st2 or {}).get("reference_label") or "BF16")
    ref_short_strip = "BF16" if "bf16" in ref_raw.lower() else _no_ellipsis(_sandwich_label(ref_raw), 14)

    if is_ref:
        accent = C_GREEN_T
    elif min_p is not None and min_p < 0.05:
        accent = C_WARN
    elif benches and s2_verdict == "non_inferior":
        accent = C_GREEN_T
    else:
        accent = C_CYAN

    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="3.5" height="{h:.1f}" rx="1.5" fill="{accent}"/>',
    ]

    # Left KL block
    if kl is not None and kl.get("mean_kl") is not None:
        mean_kl = float(kl["mean_kl"])
        vocab = kl.get("vocab_size")
        method = _no_ellipsis(_sandwich_label(str(kl.get("method") or "")))
        ref_lbl = _no_ellipsis(_sandwich_label(str(kl.get("reference_label") or "BF16")))
        ref_short = "BF16" if "bf16" in ref_lbl.lower() else _no_ellipsis(ref_lbl, 14)
        vocab_tag = ""
        if isinstance(vocab, int) and vocab >= 1000:
            v_k = f"{round(vocab / 1000.0)}K"
            vocab_tag = f" ({v_k} FP64)" if "fp64" in method.lower() or not method else f" ({v_k})"
        elif method:
            vocab_tag = f" ({_no_ellipsis(method, 14)})"
        left_title = f"FIDELITY REF ({ref_short})" if is_ref else f"FIDELITY vs {ref_short}{vocab_tag}"
        top1 = kl.get("top1_agreement_pct") if kl.get("top1_agreement_pct") is not None else kl.get("top1_pct")
        kl_col = C_GREEN_T if is_ref else C_CYAN
        if top1 is not None:
            left_val_svg = (
                f'<text x="{x + 16:.1f}" y="{y + 36:.1f}" fill="{kl_col}" font-family="{FONT_MONO}" font-size="13.0" font-weight="700">'
                f'KL {mean_kl:.4f}<tspan fill="{C_INK3}" font-weight="400"> · </tspan>'
                f'<tspan fill="{C_INK1}">Top-1 {float(top1):.1f}%</tspan></text>'
            )
        elif kl.get("delta_pct") is not None and not is_ref:
            dp = float(kl["delta_pct"])
            dp_s = f"{dp:+.1f}%" if dp >= 0 else f"−{abs(dp):.1f}%"
            left_val_svg = (
                f'<text x="{x + 16:.1f}" y="{y + 36:.1f}" fill="{kl_col}" font-family="{FONT_MONO}" font-size="13.0" font-weight="700">'
                f'KL {mean_kl:.4f}<tspan fill="{C_INK3}" font-weight="400"> · </tspan>'
                f'<tspan fill="{C_GREEN_T if dp < 0 else C_INK2}">{dp_s} vs base</tspan></text>'
            )
        else:
            left_val_svg = (
                f'<text x="{x + 16:.1f}" y="{y + 36:.1f}" fill="{kl_col}" font-family="{FONT_MONO}" font-size="13.0" font-weight="700">'
                f'KL {mean_kl:.4f} nats</text>'
            )
        out.append(
            f'<text x="{x + 16:.1f}" y="{y + 17:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10.5" font-weight="700" letter-spacing="1.3">{_esc(_no_ellipsis(left_title, 34))}</text>'
            + left_val_svg
        )
    else:
        n_b = len(benches or {})
        out.append(
            f'<text x="{x + 16:.1f}" y="{y + 17:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10.5" font-weight="700" letter-spacing="1.3">STAGE 2 FIDELITY</text>'
            f'<text x="{x + 16:.1f}" y="{y + 36:.1f}" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="13.0" font-weight="700">{n_b} Paired Benchmarks</text>'
        )

    # Middle + Right blocks
    if benches:
        items = list(benches.items())[:4]
        mid_x0 = x + 278.0  # x=318.0 for x=40.0
        right_div = x + 942.0  # x=982.0 for x=40.0
        cell_w = (right_div - mid_x0) / float(len(items))
        for idx, (bkey, brow) in enumerate(items):
            if not isinstance(brow, dict):
                continue
            cx = mid_x0 + idx * cell_w
            out.append(f'<line x1="{cx:.1f}" y1="{y + 8:.1f}" x2="{cx:.1f}" y2="{y + h - 8:.1f}" stroke="{C_LINE}" stroke-width="1"/>')
            bname = _bench_display_name(bkey)
            n_tot = int(brow.get("n") or 0)
            pct = float(brow.get("pct") or 0.0)
            hdr = f"{bname} (n={n_tot})" if n_tot > 0 else bname
            delta_raw = brow.get("delta_vs_ref_pp")
            if is_ref or delta_raw is None:
                d_span = f'<tspan dx="5" fill="{C_GREEN_T}" font-size="10.4" font-weight="600">REF</tspan>' if is_ref else ""
            else:
                dv = float(delta_raw)
                d_span = f'<tspan dx="5" fill="{_delta_color(dv)}" font-size="10.4" font-weight="600">({_fmt_signed_pp(dv, 1)})</tspan>'
            out.append(
                f'<text x="{cx + 14:.1f}" y="{y + 16.5:.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.2">{_esc(hdr)}</text>'
                f'<text x="{cx + 14:.1f}" y="{y + 36:.1f}" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="13.2" font-weight="700">{pct:.1f}%{d_span}</text>'
            )
        out.append(f'<line x1="{right_div:.1f}" y1="{y + 8:.1f}" x2="{right_div:.1f}" y2="{y + h - 8:.1f}" stroke="{C_LINE}" stroke-width="1"/>')
        tm = str((st2 or {}).get("thinking_mode") or "off").lower()
        tm_lbl = "no-think" if tm == "off" else "think: on"
        p_tag = "Holm p" if min_p_is_holm else "McNemar p"
        if is_ref:
            r_top = f"{ref_short_strip.upper()} BASELINE"
            r_top_col = C_GREEN_T
            r_bot = f"{tm_lbl} · paired ref"
        elif s2_verdict == "degraded":
            p_bit = f" ({p_tag} = {_fmt_p_val(min_p, compact=True)})" if min_p is not None else ""
            r_top = f"DEGRADED{p_bit}"
            r_top_col = C_WARN
            r_bot = f"{tm_lbl} · Δ pp vs {ref_short_strip}"
        elif min_p is not None:
            p_fmt = _fmt_p_val(min_p, compact=True)
            r_top = f"{p_tag} = {p_fmt} (n.s.)" if min_p >= 0.05 else f"{p_tag} = {p_fmt}"
            r_top_col = C_GREEN_T if (min_p >= 0.05 and s2_verdict == "non_inferior") else (C_CYAN if min_p >= 0.05 else C_WARN)
            r_bot = f"{tm_lbl} · Δ pp vs {ref_short_strip}"
        else:
            r_top = "PAIRED SUITE"
            r_top_col = C_CYAN
            r_bot = f"{tm_lbl} · Δ pp vs {ref_short_strip}"
        out.append(
            f'<text x="{x + w - 14:.1f}" y="{y + 18:.1f}" text-anchor="end" fill="{r_top_col}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700">{_esc(r_top)}</text>'
            f'<text x="{x + w - 14:.1f}" y="{y + 35:.1f}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.6">{_esc(r_bot)}</text>'
        )
    else:
        # KL-only mode (or reference without Stage 2)
        mid_x0 = x + 310.0
        right_div = x + 900.0
        out.append(f'<line x1="{mid_x0:.1f}" y1="{y + 8:.1f}" x2="{mid_x0:.1f}" y2="{y + h - 8:.1f}" stroke="{C_LINE}" stroke-width="1"/>')
        detail_bits: list[str] = []
        if kl is not None:
            if kl.get("delta_pct") is not None and not is_ref:
                dp = float(kl["delta_pct"])
                comp = _no_ellipsis(_sandwich_label(str(kl.get("comparison_label") or "baseline")), 22)
                if dp < 0:
                    detail_bits.append(f"−{abs(dp):.1f}% lower KL vs {comp}")
                else:
                    detail_bits.append(f"+{dp:.1f}% KL vs {comp}")
            if kl.get("tokens_evaluated"):
                detail_bits.append(f"{int(kl['tokens_evaluated']):,} tokens")
            if kl.get("vocab_size"):
                detail_bits.append(f"{int(kl['vocab_size']):,} vocab")
            if kl.get("method"):
                detail_bits.append(_no_ellipsis(_sandwich_label(str(kl["method"])), 28))
        mid_top = "STAGE 1 LOGIT-FIDELITY SCREENING" if not is_ref else "STAGE 1 FULL-VOCAB REFERENCE"
        mid_bot = " · ".join(detail_bits[:3]) if detail_bits else "Paired teacher-forced logprob KL divergence"
        out.append(
            f'<text x="{mid_x0 + 16:.1f}" y="{y + 17:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10.5" font-weight="700" letter-spacing="1.3">{_esc(mid_top)}</text>'
            f'<text x="{mid_x0 + 16:.1f}" y="{y + 35:.1f}" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="10.8" font-weight="600">{_esc(_no_ellipsis(mid_bot, 64))}</text>'
            f'<line x1="{right_div:.1f}" y1="{y + 8:.1f}" x2="{right_div:.1f}" y2="{y + h - 8:.1f}" stroke="{C_LINE}" stroke-width="1"/>'
            f'<text x="{x + w - 14:.1f}" y="{y + 18:.1f}" text-anchor="end" fill="{C_GREEN_T if is_ref else C_CYAN}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{_esc(f"{ref_short_strip.upper()} REF" if is_ref else "STAGE 1 KL MEASURED")}</text>'
            f'<text x="{x + w - 14:.1f}" y="{y + 35:.1f}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.6">paired KL vs {_esc(ref_short_strip)}</text>'
        )

    return "\n".join(out)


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
    for k in (1.0, 1.5, 2.0, 2.5, 5.0, 7.5, 10.0):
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


def _conc_agg(row: dict[str, Any]) -> float | None:
    """Return consistent end-to-end wall aggregate throughput (`agg_tok_s`)."""
    raw = row.get("agg_tok_s")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _layer_is_local(info: dict[str, Any] | None, coord_ids: set[str]) -> bool:
    """Determine whether a layer executes all experts locally on coordinator node(s)."""
    if not isinstance(info, dict):
        return False
    if "local_complete" in info:
        return bool(info.get("local_complete"))
    exps = info.get("experts")
    if isinstance(exps, dict) and exps:
        active_nodes = [str(k) for k, v in exps.items() if int(v or 0) > 0]
        if active_nodes and all(nid in coord_ids for nid in active_nodes):
            return True
    return False


def _pick_peak_conc(metrics: dict[str, Any]) -> dict[str, Any] | None:
    conc = metrics.get("concurrency") or []
    best = None
    best_agg = -1.0
    for row in conc:
        if isinstance(row, dict):
            agg = _conc_agg(row)
            if agg is not None and (best is None or agg > best_agg):
                best = dict(row)
                best["agg_tok_s"] = agg
                best["is_b32"] = False
                best_agg = agg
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
            out[nid] = (C_VIOLET, C_VIOLET_T) if kind == "metal" else (C_GREEN, C_GREEN_T)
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

    is_eth = any(tok in tr for tok in ("100gbe", "50gbe", "25gbe", "10gbe", "2.5gbe", "2_5gbe", "2p5gbe", "1gbe", "ethernet"))
    is_tb5 = (not is_eth) and ("tb5" in tr or "thunderbolt5" in tr or "thunderbolt_5" in tr or "thunderbolt 5" in tr)
    is_tb4 = (not is_eth) and ("tb4" in tr or "thunderbolt4" in tr or "thunderbolt_4" in tr or "thunderbolt 4" in tr)
    is_pcie = (not is_eth) and ("pcie" in tr)
    is_roce = (not is_tb5) and (not is_eth) and ("roce" in tr or "rdma" in tr)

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
        eff_measured = float(lk.get("effective_gbps") or 0.0)
        is_tb5_nic = (
            "tb5_pcie" in tr
            or "25g_tb5" in tr
            or ("100gbe" in tr and 0.0 < eff_measured < 40.0)
            or ("100gbe" in tr and int(lk.get("mtu") or 0) == 2034)
        )
        if is_tb5_nic:
            medium = "tb5_nic"
            gbps = eff_measured if eff_measured > 0.0 else 25.0
            short = "25G+ TB5 NIC"
            detail = f"~{eff_measured:.0f}G TCP" if eff_measured > 0.0 else (f"{float(rtt):g} µs" if rtt is not None else "MTU 2034")
            color = C_WIRE_T
        else:
            medium = "eth"
            eff_gbps = float(gbps) if gbps else 0.0
            if eff_gbps <= 0.0:
                if "100gbe" in tr:
                    eff_gbps = 100.0
                elif "50gbe" in tr:
                    eff_gbps = 50.0
                elif "25gbe" in tr:
                    eff_gbps = 25.0
                elif "2.5gbe" in tr or "2_5gbe" in tr or "2p5gbe" in tr:
                    eff_gbps = 2.5
                elif "10gbe" in tr and "single_10gbe" not in tr and "dual_10gbe_striped" not in tr:
                    eff_gbps = 10.0
                elif "1gbe" in tr:
                    eff_gbps = 1.0
            gbps = eff_gbps if eff_gbps > 0.0 else gbps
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
    afd_links = [link for link in classified if link["scope"] == "afd"]
    peer_links = [link for link in classified if link["scope"] == "peer"]
    intra_links = [link for link in classified if link["scope"] == "intra"]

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
    afd_targets = {link["to"] if link["from"] in coord_ids else link["from"] for link in afd_links}
    distinct_afd_media = {link["medium"] for link in afd_links}
    is_dual_striped = len(workers) == 2 and len(afd_targets) >= 2 and len(peer_links) >= 1 and len(distinct_afd_media) == 1
    is_chain_2mac = len(workers) == 2 and len(afd_targets) == 1 and len(peer_links) >= 1
    is_hetero_star = len(workers) >= 2 and not is_dual_striped and not is_chain_2mac

    # Concise AFD link summary (only label Ethernet TCP dual-links as "Striped")
    if is_dual_striped:
        gbps0 = afd_links[0]["gbps"]
        med0 = afd_links[0]["medium"]
        all_same = all(abs(link["gbps"] - gbps0) < 0.1 for link in afd_links)
        if all_same and gbps0 and med0 == "eth":
            afd_summary = f"{len(afd_links)}× {gbps0:g} GbE Striped"
        elif all_same:
            afd_summary = f"{len(afd_links)}× {afd_links[0]['short']}"
        else:
            afd_summary = " + ".join(link["short"] for link in afd_links[:2])
        afd_color = afd_links[0]["color"]
    elif is_hetero_star and afd_links:
        uniq_shorts = list(dict.fromkeys(link["short"] for link in afd_links))
        if len(uniq_shorts) == 1 and len(afd_links) > 1:
            afd_summary = f"{len(afd_links)}× {uniq_shorts[0]}"
        else:
            afd_summary = " + ".join(uniq_shorts[:2]) + ("…" if len(uniq_shorts) > 2 else "")
        afd_color = C_CYAN if any(link["medium"] in ("rdma", "tb5") for link in afd_links) else C_WIRE_T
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
        first_rem = next((i for i in range(n_layers_m) if not _layer_is_local(by_l.get(i), coord_ids)), None)
        if first_rem is not None and first_rem > 0:
            actual_prefix_k = first_rem
            if any(_layer_is_local(by_l.get(i), coord_ids) for i in range(first_rem, n_layers_m)):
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
        short_split = _trunc(_sandwich_label(str(pl.get("spec") or policy)).upper(), 18)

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
    compact = h < 165.0
    if compact:
        row_pitch = 27.5 if n <= 4 else 23.0
        start_y = y + (34.0 if n <= 4 else 32.0)
        bar_h = 14
        txt_y_off = 11.0
        txt_fs = "12"
    else:
        row_pitch = 32.0 if n <= 4 else 27.0
        start_y = y + (42.0 if n <= 4 else 38.0)
        bar_h = 15
        txt_y_off = 12.0
        txt_fs = "12.5"

    for idx, (lbl, val, col) in enumerate(bars):
        ry = start_y + idx * row_pitch
        fw = max(4.0, (val / max_v) * track_w)
        out.append(
            f'<text x="{x + 18:.1f}" y="{ry + txt_y_off:.1f}" fill="{C_INK2}" font-family="{FONT_UI}" font-size="{txt_fs}" font-weight="600">{_esc(_trunc(lbl, 16))}</text>'
            f'<rect x="{track_x:.1f}" y="{ry:.1f}" width="{track_w:.1f}" height="{bar_h}" rx="2" fill="rgba(255,255,255,0.055)"/>'
            f'<rect x="{track_x:.1f}" y="{ry:.1f}" width="{fw:.1f}" height="{bar_h}" rx="2" fill="{col}"/>'
            f'<text x="{x + w - 18:.1f}" y="{ry + txt_y_off:.1f}" text-anchor="end" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="{txt_fs}" font-weight="700">{_esc(_fmt(val, 1))}</text>'
        )
    return "\n".join(out)


def _render_concurrency_chart(
    conc_rows: list[dict[str, Any]],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    mode_tag: str = "",
) -> str:
    pts = _select_plot_points(conc_rows, max_pts=5)
    c_min = int(pts[0]["concurrency"])
    c_max = int(pts[-1]["concurrency"])
    title_sfx = f", {mode_tag}" if mode_tag else ""
    paired = all("decode_span" in p for p in pts)
    main_label, other_label = ("End-to-end", "Decode") if paired else ("Aggregate", "Per-user")
    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<text x="{x + 18:.1f}" y="{y + 23:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.6">CONCURRENCY SCALING (C={c_min} → C={c_max}{_esc(title_sfx)})</text>',
        f'<line x1="{x + w - 208:.1f}" y1="{y + 19:.1f}" x2="{x + w - 192:.1f}" y2="{y + 19:.1f}" stroke="{C_MAG_4}" stroke-width="2.5"/>',
        f'<text x="{x + w - 186:.1f}" y="{y + 23:.1f}" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="10">{main_label}</text>',
        f'<line x1="{x + w - 116:.1f}" y1="{y + 19:.1f}" x2="{x + w - 100:.1f}" y2="{y + 19:.1f}" stroke="{C_MAG_5}" stroke-width="1.6" stroke-dasharray="3 2.5"/>',
        f'<text x="{x + w - 94:.1f}" y="{y + 23:.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10">{other_label}</text>',
    ]

    agg_vals = [float(_conc_agg(p) or 0.0) for p in pts]
    pu_vals = [p["decode_span"] for p in pts] if paired else [
        float(p["per_user_tok_s"]) if p.get("per_user_tok_s") is not None else float(_conc_agg(p) or 0.0) / max(1, int(p["concurrency"]))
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
        lbl_y = max(y + 42.0, (min(ay, uy) if paired else ay) - 10.0)
        secondary = _fmt(pu_vals[i], 1) + ("" if paired else "/u")
        out.append(
            f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="4.2" fill="{C_MAG_4}" stroke="{C_SCREEN}" stroke-width="1.5"/>'
            f'<text x="{ax:.1f}" y="{lbl_y:.1f}" text-anchor="middle" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{_esc(_fmt(agg_vals[i], 1))}</text>'
            f'<circle cx="{ux:.1f}" cy="{uy:.1f}" r="2.8" fill="{C_MAG_5}" fill-opacity="0.88"/>'
            f'<text x="{ax:.1f}" y="{y_bot + 15:.1f}" text-anchor="middle" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="11" font-weight="700">C={int(p["concurrency"])}</text>'
            f'<text x="{ax:.1f}" y="{y_bot + 29:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.5">{_esc(secondary)}</text>'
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
        coord_id_set = {str(n.get("id")) for n in ta["coords"]}
        if _layer_is_local(info, coord_id_set):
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
    coord_id_set = {str(n.get("id")) for n in ta["coords"]}
    if policy == "bitmask":
        loc_n = sum(1 for i in range(n_layers) if _layer_is_local(by_layer.get(i), coord_id_set))
        rem_n = n_layers - loc_n
        w_col = node_colors.get(str(ta["workers"][0].get("id")), (C_VIOLET, C_VIOLET_T))[1] if ta["workers"] else C_VIOLET_T
        spans.append(f'<tspan fill="{c_bright}">{loc_n}L {_esc(_trunc(c_leg, 22))} (bitmask)</tspan>')
        if rem_n > 0:
            spans.append(f'<tspan fill="{w_col}">{rem_n}L {_esc(_trunc(w_leg_base or "Worker", 22))} MoE</tspan>')
    elif is_hybrid and actual_k is not None and 0 < actual_k < n_layers:
        loc_n = sum(1 for i in range(n_layers) if _layer_is_local(by_layer.get(i), coord_id_set))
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
                ep_lbls = [label_map.get(nid, nid) for nid, _ in sig[:2]]
                if len(ep_lbls) == 2 and ep_lbls[0].endswith(" R0") and ep_lbls[1].endswith(" R1") and ep_lbls[0][:-3] == ep_lbls[1][:-3]:
                    desc = f"2× {ep_lbls[0][:-3]}"
                else:
                    desc = "+".join(ep_lbls)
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
    standalone: bool = False,
) -> str:
    """Option B Mirrored Cluster Fabric Graph: CUDA left, AFD wire pill center, Metal right.

    `2x DGX Spark` renders as two distinct physical squares linked via 400G RoCEv2 (mirroring 2x Mac).
    When `standalone=True` (table-header `fabric.svg`), drops the title and sim-disclosure rows and
    scales typography up for crisp legibility in narrow README table columns.
    """
    coords = ta["coords"]
    workers = ta["workers"]
    coord = coords[0] if coords else {"id": "coord", "label": "Coordinator"}
    coord_blob = f"{coord.get('device', '')} {coord.get('label', '')} {coord.get('gpu_sku', '')}".lower()
    is_dual_spark = (len(coords) >= 2 and "spark" in coord_blob) or (ta["total_coord_devs"] >= 2 and "spark" in coord_blob)
    is_dual_coord_nodes = is_dual_spark or len(coords) >= 2
    c_lbl = (
        _trunc(ta["hw_coord_txt"].replace("RTX PRO ", "RTX "), 18)
        if len(coords) > 1
        else _readable_graph_label(str(coord.get("label") or coord.get("device") or "Coord"))
    )
    ib = ta["intra_badge"]
    n_eff = max(ta["node_count_eff"], (2 if is_dual_coord_nodes else 1) + len(workers))
    afd_tok = _short_link_token(ta["afd_links"][0]) if ta["afd_links"] else "AFD"
    peer_tok = _short_link_token(ta["peer_links"][0]) if ta["peer_links"] else ""
    pl = topo.get("placement") or {}
    local_k = ta.get("actual_prefix_k")
    if local_k is None and pl.get("local_layers") is not None:
        try:
            local_k = int(pl["local_layers"])
        except (TypeError, ValueError):
            local_k = None

    is_dual_wire = len(workers) == 2 and (
        ta["is_dual_striped"] or (not ta["peer_links"] and len(ta["afd_links"]) >= 2)
    )
    has_left_br = is_dual_coord_nodes
    has_right_br = bool(ta["peer_links"]) and len(workers) >= 2

    if not workers:
        topo_tag = f"{n_eff}-NODE LOCAL-ONLY"
        tag_col = C_GREEN_T
    elif is_dual_wire:
        afd_pfx = f"{len(ta['afd_links'])}×{afd_tok}" if ta["afd_links"] else "DUAL"
        topo_tag = f"{n_eff}-NODE DUAL-LINK · {afd_pfx}" + (f" + {peer_tok}" if peer_tok else "")
        tag_col = C_CYAN if (ta["peer_links"] and ta["peer_links"][0]["medium"] in ("tb5", "rdma")) else ta["afd_color"]
    elif is_dual_spark and len(workers) >= 1:
        roce_s = ib["short"].split()[0].upper() if (ib and ib.get("short")) else "400G"
        topo_tag = f"{n_eff}-NODE · {roce_s} RoCE + {afd_tok}" + (f" + {peer_tok}" if peer_tok else "")
        tag_col = C_CYAN
    elif ta["is_chain_2mac"]:
        topo_tag = f"{n_eff}-NODE CHAIN · {afd_tok}" + (f" + {peer_tok}" if peer_tok else "")
        tag_col = C_CYAN if (ta["peer_links"] and ta["peer_links"][0]["medium"] in ("tb5", "rdma")) else ta["afd_color"]
    elif ta["is_hetero_star"]:
        topo_tag = f"{n_eff}-NODE {'MIXED FABRIC' if len({link['medium'] for link in ta['afd_links']}) > 1 else 'STAR FABRIC'}"
        tag_col = C_CYAN if any(link["medium"] in ("rdma", "tb5") for link in ta["afd_links"]) else C_INK2
    elif ta.get("intra_confirmed") and ib and "roce" in ib["short"].lower():
        topo_tag = f"{n_eff}-NODE AFD · {ib['short'].upper()}"
        tag_col = C_CYAN
    else:
        topo_tag = f"{n_eff}-NODE AFD"
        tag_col = C_INK2

    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{7 if standalone else 4}" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="{1.2 if standalone else 1.0:.1f}"/>'
    ]
    if not standalone:
        out.append(
            f'<text x="{x + 14:.1f}" y="{y + 16.5:.1f}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10.5" font-weight="700" letter-spacing="1.4">CLUSTER FABRIC GRAPH</text>'
        )
        out.append(
            f'<text x="{x + w - 14:.1f}" y="{y + 16.5:.1f}" text-anchor="end" fill="{tag_col}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">{_esc(_trunc(topo_tag, 38))}</text>'
        )

    # Vertical layout band & typography scaled for standalone table headers vs embedded card slot
    if standalone:
        y_top = y + 8.0
        y_bot = y + h - 8.0
        two_h, two_gap = 40.0, 10.0
        one_h = 54.0
        fs_t2, fs_s2 = 13.4, 10.4
        fs_t1, fs_s1 = 14.5, 11.2
        fs_pill, pill_h = 12.2, 30.0
        fs_wire_sub = 10.2
        fs_br_t, fs_br_s = 11.8, 10.2
        box_rx = 5.0
        sw_hi, sw_lo = 1.6, 1.45
        wire_sw = 2.1
        br_sw = 1.9
    else:
        y_top = y + 23.0
        y_bot = y + (h - 18.0 if sim_disclosure else h - 9.0)
        two_h, two_gap = 26.0, 6.5
        one_h = 38.0
        fs_t2, fs_s2 = 10.0, 7.9
        fs_t1, fs_s1 = 10.4, 8.3
        fs_pill, pill_h = 9.6, 20.5
        fs_wire_sub = 8.1
        fs_br_t, fs_br_s = 9.4, 8.2
        box_rx = 3.5
        sw_hi, sw_lo = 1.2, 1.1
        wire_sw = 1.65
        br_sw = 1.45

    cy = (y_top + y_bot) / 2.0
    y2_top = cy - (two_h + two_gap) / 2.0
    y2_bot = cy + (two_h + two_gap) / 2.0

    def _draw_node_box(
        bx: float,
        by_center: float,
        bw: float,
        bh: float,
        title: str,
        sub: str,
        *,
        fill: str,
        stroke: str,
        title_col: str,
        sub_col: str,
        fs_t: float,
        fs_s: float,
        sw: float,
        max_chars: int,
    ) -> str:
        t_clean = _trunc(title, max_chars)
        s_clean = _trunc(sub, max_chars + 4) if sub else ""
        fs_t_eff = min(fs_t, max(8.0 if not standalone else 10.5, (bw - 14.0) / max(1.0, len(t_clean) * 0.66)))
        fs_s_eff = min(fs_s, max(7.2 if not standalone else 9.0, (bw - 14.0) / max(1.0, len(s_clean) * 0.63))) if s_clean else fs_s
        if s_clean:
            ty = by_center - bh * 0.08
            sy = by_center + bh * 0.31
            return (
                f'<rect x="{bx:.1f}" y="{by_center - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{box_rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
                f'<text x="{bx + bw / 2:.1f}" y="{ty:.1f}" text-anchor="middle" fill="{title_col}" font-family="{FONT_MONO}" font-size="{fs_t_eff:.1f}" font-weight="700">{_esc(t_clean)}</text>'
                f'<text x="{bx + bw / 2:.1f}" y="{sy:.1f}" text-anchor="middle" fill="{sub_col}" font-family="{FONT_MONO}" font-size="{fs_s_eff:.1f}">{_esc(s_clean)}</text>'
            )
        return (
            f'<rect x="{bx:.1f}" y="{by_center - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{box_rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
            f'<text x="{bx + bw / 2:.1f}" y="{by_center + fs_t_eff * 0.34:.1f}" text-anchor="middle" fill="{title_col}" font-family="{FONT_MONO}" font-size="{fs_t_eff:.1f}" font-weight="700">{_esc(t_clean)}</text>'
        )

    def _draw_left_bracket(bx_right: float, yt: float, yb: float) -> str:
        col = ib["color"] if ib else C_CYAN
        if is_dual_spark:
            top_s = "400G"
            bot_s = "RoCEv2"
            if ib and ib.get("short"):
                parts_ib = ib["short"].split()
                if parts_ib:
                    top_s = parts_ib[0]
                if len(parts_ib) > 1:
                    bot_s = parts_ib[1]
        else:
            top_s = f"TP={ta['total_coord_devs']}"
            bot_s = (ib["short"].split()[0] if (ib and ib.get("short")) else "sync")
        bx = bx_right - (12.0 if standalone else 10.0)
        ym = (yt + yb) / 2.0
        tx = bx - (8.0 if standalone else 6.0)
        return (
            f'<path d="M{bx_right:.1f} {yt:.1f}H{bx:.1f}V{yb:.1f}H{bx_right:.1f}" fill="none" stroke="{col}" stroke-width="{br_sw:.2f}" stroke-dasharray="4.5 2.8"/>'
            f'<text x="{tx:.1f}" y="{ym - (4.0 if standalone else 2.5):.1f}" text-anchor="end" fill="{col}" font-family="{FONT_MONO}" font-size="{fs_br_t:.1f}" font-weight="700">{_esc(_trunc(top_s, 8))}</text>'
            f'<text x="{tx:.1f}" y="{ym + (11.5 if standalone else 9.0):.1f}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="{fs_br_s:.1f}">{_esc(_trunc(bot_s, 8))}</text>'
        )

    def _draw_right_bracket(bx_left: float, yt: float, yb: float) -> str:
        plk0 = ta["peer_links"][0] if ta["peer_links"] else None
        col = ta["peer_color"] if ta.get("peer_color") else C_CYAN
        if plk0 and plk0["medium"] == "tb5":
            short_s = plk0["short"]
            if "RDMA" in short_s.upper():
                top_s = short_s.replace(" RDMA", "").replace(" rdma", "").strip()
                bot_s = "RDMA"
            elif "TCP" in short_s.upper():
                top_s = short_s.replace(" Plain TCP", "").replace(" TCP", "").strip()
                bot_s = "TCP"
            else:
                top_s, bot_s = short_s, "TB5"
        elif plk0:
            top_s = _short_link_token(plk0)
            bot_s = (plk0.get("detail") or "peer").split("·")[0].strip()
        else:
            top_s, bot_s = "Peer", ""
        bx = bx_left + (12.0 if standalone else 10.0)
        ym = (yt + yb) / 2.0
        tx = bx + (8.0 if standalone else 6.0)
        return (
            f'<path d="M{bx_left:.1f} {yt:.1f}H{bx:.1f}V{yb:.1f}H{bx_left:.1f}" fill="none" stroke="{col}" stroke-width="{br_sw:.2f}" stroke-dasharray="4.5 2.8"/>'
            f'<text x="{tx:.1f}" y="{ym - (4.0 if standalone else 2.5):.1f}" fill="{col}" font-family="{FONT_MONO}" font-size="{fs_br_t:.1f}" font-weight="700">{_esc(_trunc(top_s, 8))}</text>'
            f'<text x="{tx:.1f}" y="{ym + (11.5 if standalone else 9.0):.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="{fs_br_s:.1f}">{_esc(_trunc(bot_s, 8))}</text>'
        )

    def _worker_sub(wk: dict[str, Any], idx: int, *, dual_direct: bool = False) -> str:
        raw_l = str(wk.get("label") or "")
        if "0..192" in raw_l:
            return f"E 0–191 · NIC {idx}" if dual_direct else ("E 0–191 · relay" if has_right_br and idx == 0 else "E 0–191")
        if "192..384" in raw_l:
            return f"E 192–383 · NIC {idx}" if dual_direct else "E 192–383"
        if ta["worker_mode"] == "TP=2":
            return "TP=2 I/2 · relay" if (has_right_br and idx == 0) else "TP=2 I/2"
        if len(workers) >= 2:
            if dual_direct:
                return f"Rank {idx} · NIC {idx}"
            return f"Rank {idx} · relay" if (has_right_br and idx == 0) else f"Rank {idx}"
        return "Metal 4 MoE" if str(wk.get("kind") or "").lower() == "metal" else "CUDA Worker"

    def _pill_label_short() -> tuple[str, str]:
        afd0 = ta["afd_links"][0] if ta["afd_links"] else None
        if is_dual_wire:
            if afd0 and afd0["medium"] == "eth" and afd0["gbps"]:
                return f"2× {afd0['gbps']:g}GbE", "parallel direct"
            return (f"2× {_short_link_token(afd0)}" if afd0 else "2× Direct"), "parallel direct"
        if afd0 and afd0["medium"] == "tb5_nic":
            return "25G+ TB5 NIC", "AFD BF16 TCP"
        if afd0 and afd0["medium"] == "eth" and afd0["gbps"]:
            return f"{afd0['gbps']:g}GbE", "AFD BF16 TCP"
        if afd0:
            return _short_link_token(afd0), "AFD BF16"
        return (ta["afd_summary"] or "AFD"), "AFD wire"

    # ---- Shape 1: Local-only (no remote workers) ----
    if not workers:
        if is_dual_coord_nodes:
            bw = 180.0
            bx = x + (w - bw) / 2.0 + 26.0
            out.append(_draw_left_bracket(bx - 3.0, y2_top, y2_bot))
            out.append(_draw_node_box(bx, y2_top, bw, two_h, "Spark 0 · GB10" if is_dual_spark else "Coord 0", "All layers local", fill="rgba(118,167,19,0.16)", stroke=C_GREEN_T, title_col=C_GREEN_T, sub_col=C_INK2, fs_t=fs_t2, fs_s=fs_s2, sw=sw_hi, max_chars=20))
            out.append(_draw_node_box(bx, y2_bot, bw, two_h, "Spark 1 · GB10" if is_dual_spark else "Coord 1", f"TP={ta['total_coord_devs']} local", fill="rgba(118,167,19,0.10)", stroke="#6F9F12", title_col="#8FC424", sub_col=C_INK3, fs_t=fs_t2, fs_s=fs_s2, sw=sw_lo, max_chars=20))
        else:
            bw = 280.0
            bx = x + (w - bw) / 2.0
            is_metal_local = str((coords[0].get("kind") if coords else "") or "").lower() == "metal"
            box_fill = "rgba(125,119,242,0.15)" if is_metal_local else "rgba(118,167,19,0.15)"
            box_col = C_VIOLET_T if is_metal_local else C_GREEN_T
            out.append(_draw_node_box(bx, cy, bw, one_h, c_lbl, "All layers local · standalone", fill=box_fill, stroke=box_col, title_col=box_col, sub_col=C_INK3, fs_t=fs_t1, fs_s=fs_s1, sw=sw_hi, max_chars=30))
        if sim_disclosure and not standalone:
            out.append(f'<text x="{x + 14:.1f}" y="{y + h - 7:.1f}" fill="{C_WARN}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600">{_esc(_trunc(sim_disclosure, 96))}</text>')
        return "\n".join(out)

    # ---- Compute balanced horizontal columns (left CUDA, center AFD wire, right Metal) ----
    pad_l = (84.0 if standalone else 79.0) if has_left_br else (18.0 if standalone else 16.0)
    pad_r = (84.0 if standalone else 79.0) if has_right_br else (18.0 if standalone else 16.0)
    wire_w = 108.0 if (has_left_br and has_right_br) else (116.0 if (has_left_br or has_right_br) else 124.0)
    avail_boxes = w - pad_l - pad_r - wire_w
    left_w = round(avail_boxes * 0.5, 1)
    right_w = round(avail_boxes - left_w, 1)
    lx_box = x + pad_l
    rx_box = lx_box + left_w + wire_w
    mid_x = lx_box + left_w + wire_w / 2.0
    max_ch_l = max(13, int(left_w / (fs_t2 * 0.68 if is_dual_coord_nodes else fs_t1 * 0.66)))
    max_ch_r = max(13, int(right_w / (fs_t2 * 0.68 if len(workers) >= 2 else fs_t1 * 0.66)))

    # ---- Left Side: Coordinator(s) ----
    if is_dual_coord_nodes:
        out.append(_draw_left_bracket(lx_box - 3.0, y2_top, y2_bot))
        k_sub = f"Master · K={local_k}" if local_k is not None else "Master · TP=2"
        if is_dual_spark:
            t0 = "Spark 0" if standalone else "Spark 0 · GB10"
            t1 = "Spark 1" if standalone else "Spark 1 · GB10"
            s1 = "TP=2 · GB10" if standalone else "TP=2 peer"
        else:
            t0 = _readable_graph_label(str(coords[0].get("label") or coords[0].get("device") or "Coord 0"))
            t1 = _readable_graph_label(str(coords[1].get("label") or coords[1].get("device") or "Coord 1"))
            s1 = f"TP={ta['total_coord_devs']} peer"
        out.append(_draw_node_box(lx_box, y2_top, left_w, two_h, t0, k_sub, fill="rgba(118,167,19,0.16)", stroke=C_GREEN_T, title_col=C_GREEN_T, sub_col=C_INK2, fs_t=fs_t2, fs_s=fs_s2, sw=sw_hi, max_chars=max_ch_l))
        out.append(_draw_node_box(lx_box, y2_bot, left_w, two_h, t1, s1, fill="rgba(118,167,19,0.10)", stroke="#6F9F12", title_col="#8FC424", sub_col=C_INK3, fs_t=fs_t2, fs_s=fs_s2, sw=sw_lo, max_chars=max_ch_l))
        left_anchor_y = y2_top
    else:
        if is_dual_wire:
            c_sub = (f"PCIe TP={ta['total_coord_devs']} · 2× NIC" if (ib and ib["medium"] == "pcie") else f"TP={ta['total_coord_devs']} · 2× NIC" if ta["total_coord_devs"] > 1 else "2× NIC Striped")
        elif ib and ib["medium"] == "pcie":
            c_sub = f"PCIe TP={ta['total_coord_devs']}" + (f" · K={local_k}" if local_k is not None else "")
        elif local_k is not None:
            c_sub = f"CUDA · K={local_k}"
        else:
            c_sub = "CUDA Coordinator"
        out.append(_draw_node_box(lx_box, cy, left_w, one_h, c_lbl, c_sub, fill="rgba(118,167,19,0.15)", stroke=C_GREEN_T, title_col=C_GREEN_T, sub_col=C_INK2, fs_t=fs_t1, fs_s=fs_s1, sw=sw_hi, max_chars=max_ch_l))
        left_anchor_y = cy

    # ---- Right Side: Worker(s) + Center AFD Wire(s) ----
    pill_txt, wire_sub = _pill_label_short()
    afd_col = ta["afd_color"] or C_WIRE_T
    fs_pill_eff = min(fs_pill, 8.6) if len(pill_txt) > 9 else fs_pill
    pill_w = min(wire_w - 8.0, max(68.0 if not standalone else 78.0, len(pill_txt) * (fs_pill_eff * 0.66) + 18.0))

    if len(workers) == 1:
        w0 = workers[0]
        _, w0_b = node_colors.get(str(w0.get("id")), (C_VIOLET, C_VIOLET_T))
        w0_l = _readable_graph_label(str(w0.get("label") or w0.get("device") or "Worker"))
        out.append(_draw_node_box(rx_box, cy, right_w, one_h, w0_l, _worker_sub(w0, 0), fill="rgba(125,119,242,0.16)", stroke=w0_b, title_col=w0_b, sub_col=C_INK2, fs_t=fs_t1, fs_s=fs_s1, sw=sw_hi, max_chars=max_ch_r))
        # Wire from left_anchor_y -> cy
        if abs(left_anchor_y - cy) < 1.0:
            out.append(f'<line x1="{lx_box + left_w:.1f}" y1="{cy:.1f}" x2="{rx_box:.1f}" y2="{cy:.1f}" stroke="{afd_col}" stroke-width="{wire_sw:.2f}"/>')
            py = cy
        else:
            bend1 = lx_box + left_w + 16.0
            bend2 = bend1 + 18.0
            out.append(f'<path d="M{lx_box + left_w:.1f} {left_anchor_y:.1f}H{bend1:.1f}L{bend2:.1f} {cy:.1f}H{rx_box:.1f}" fill="none" stroke="{afd_col}" stroke-width="{wire_sw:.2f}"/>')
            py = cy
        out.append(
            f'<rect x="{mid_x - pill_w / 2:.1f}" y="{py - pill_h / 2:.1f}" width="{pill_w:.1f}" height="{pill_h:.1f}" rx="{pill_h / 2:.1f}" fill="{C_PANEL}" stroke="{afd_col}" stroke-width="1.15"/>'
            f'<text x="{mid_x:.1f}" y="{py + fs_pill_eff * 0.34:.1f}" text-anchor="middle" fill="{afd_col}" font-family="{FONT_MONO}" font-size="{fs_pill_eff:.1f}" font-weight="700">{_esc(pill_txt)}</text>'
            f'<text x="{mid_x:.1f}" y="{py + pill_h / 2 + (14.5 if standalone else 11.5):.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="{fs_wire_sub:.1f}">{_esc(wire_sub)}</text>'
        )
    elif len(workers) == 2:
        w0, w1 = workers[0], workers[1]
        _, w0_b = node_colors.get(str(w0.get("id")), (C_VIOLET, C_VIOLET_T))
        _, w1_b = node_colors.get(str(w1.get("id")), (C_VIOLET_2, C_VIOLET_2_T))
        w0_l = _readable_graph_label(str(w0.get("label") or w0.get("device") or "Mac 0"))
        w1_l = _readable_graph_label(str(w1.get("label") or w1.get("device") or "Mac 1"))
        out.append(_draw_node_box(rx_box, y2_top, right_w, two_h, w0_l, _worker_sub(w0, 0, dual_direct=is_dual_wire), fill="rgba(125,119,242,0.16)", stroke=w0_b, title_col=w0_b, sub_col=C_INK2, fs_t=fs_t2, fs_s=fs_s2, sw=sw_hi, max_chars=max_ch_r))
        out.append(_draw_node_box(rx_box, y2_bot, right_w, two_h, w1_l, _worker_sub(w1, 1, dual_direct=is_dual_wire), fill="rgba(196,181,253,0.12)", stroke=w1_b, title_col=w1_b, sub_col=C_INK3, fs_t=fs_t2, fs_s=fs_s2, sw=sw_lo, max_chars=max_ch_r))
        if has_right_br:
            out.append(_draw_right_bracket(rx_box + right_w + 3.0, y2_top, y2_bot))

        if is_dual_wire:
            # Two parallel wires fanning from coordinator to both workers
            sy0 = (y2_top if is_dual_coord_nodes else cy - (9.0 if standalone else 7.0))
            sy1 = (y2_bot if is_dual_coord_nodes else cy + (9.0 if standalone else 7.0))
            b1 = mid_x - 24.0
            b2 = mid_x + 24.0
            out.append(
                f'<path d="M{lx_box + left_w:.1f} {sy0:.1f}H{b1:.1f}L{b2:.1f} {y2_top:.1f}H{rx_box:.1f}" fill="none" stroke="{afd_col}" stroke-width="{wire_sw:.2f}"/>'
                f'<path d="M{lx_box + left_w:.1f} {sy1:.1f}H{b1:.1f}L{b2:.1f} {y2_bot:.1f}H{rx_box:.1f}" fill="none" stroke="{afd_col}" stroke-width="{wire_sw:.2f}"/>'
                f'<rect x="{mid_x - pill_w / 2:.1f}" y="{cy - pill_h / 2:.1f}" width="{pill_w:.1f}" height="{pill_h:.1f}" rx="{pill_h / 2:.1f}" fill="{C_PANEL}" stroke="{afd_col}" stroke-width="1.15"/>'
                f'<text x="{mid_x:.1f}" y="{cy + fs_pill_eff * 0.34:.1f}" text-anchor="middle" fill="{afd_col}" font-family="{FONT_MONO}" font-size="{fs_pill_eff:.1f}" font-weight="700">{_esc(pill_txt)}</text>'
            )
        else:
            # Single AFD wire to Rank 0 (Mac 0), which relays to Rank 1 over peer link
            if abs(left_anchor_y - y2_top) < 1.0:
                out.append(f'<line x1="{lx_box + left_w:.1f}" y1="{y2_top:.1f}" x2="{rx_box:.1f}" y2="{y2_top:.1f}" stroke="{afd_col}" stroke-width="{wire_sw:.2f}"/>')
                py = y2_top
            else:
                b1 = lx_box + left_w + 16.0
                b2 = b1 + 20.0
                out.append(f'<path d="M{lx_box + left_w:.1f} {left_anchor_y:.1f}H{b1:.1f}L{b2:.1f} {y2_top:.1f}H{rx_box:.1f}" fill="none" stroke="{afd_col}" stroke-width="{wire_sw:.2f}"/>')
                py = y2_top
            out.append(
                f'<rect x="{mid_x - pill_w / 2:.1f}" y="{py - pill_h / 2:.1f}" width="{pill_w:.1f}" height="{pill_h:.1f}" rx="{pill_h / 2:.1f}" fill="{C_PANEL}" stroke="{afd_col}" stroke-width="1.15"/>'
                f'<text x="{mid_x:.1f}" y="{py + fs_pill_eff * 0.34:.1f}" text-anchor="middle" fill="{afd_col}" font-family="{FONT_MONO}" font-size="{fs_pill_eff:.1f}" font-weight="700">{_esc(pill_txt)}</text>'
                f'<text x="{mid_x:.1f}" y="{py + pill_h / 2 + (16.0 if standalone else 12.0):.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="{fs_wire_sub:.1f}">{_esc(wire_sub)}</text>'
            )
    else:
        # 3+ workers stacked cleanly
        shown_w = workers[:3]
        extra_w = len(workers) - len(shown_w)
        box_h3 = 27.0 if standalone else 17.5
        gap3 = 5.0 if standalone else 3.5
        row_ys = [cy - (box_h3 + gap3), cy, cy + (box_h3 + gap3)]
        for wi, (wk, wy) in enumerate(zip(shown_w, row_ys)):
            wid = str(wk.get("id"))
            lk = next((link for link in ta["afd_links"] if link["to"] == wid or link["from"] == wid), ta["afd_links"][wi] if wi < len(ta["afd_links"]) else None)
            lcol = lk["color"] if lk else afd_col
            ltxt = _short_link_token(lk) if lk else "AFD"
            nf, nb = node_colors.get(wid, (C_VIOLET, C_VIOLET_T))
            wl = _readable_graph_label(str(wk.get("label") or wk.get("device") or wid))
            if extra_w > 0 and wi == len(shown_w) - 1:
                wl = f"{_trunc(wl, max_ch_r - 3)} +{extra_w}"
            src_y = cy + (-8.0 if wi == 0 else (8.0 if wi == len(shown_w) - 1 else 0.0))
            out.append(
                f'<path d="M{lx_box + left_w:.1f} {src_y:.1f}H{lx_box + left_w + 18:.1f}L{lx_box + left_w + 36:.1f} {wy:.1f}H{rx_box:.1f}" fill="none" stroke="{lcol}" stroke-width="1.4"/>'
                f'<text x="{(lx_box + left_w + 36 + rx_box) / 2:.1f}" y="{wy - 3.5:.1f}" text-anchor="middle" fill="{lcol}" font-family="{FONT_MONO}" font-size="{9.5 if standalone else 8.0:.1f}" font-weight="600">{_esc(_trunc(ltxt, 14))}</text>'
            )
            out.append(_draw_node_box(rx_box, wy, right_w, box_h3, wl, "", fill=f"{nf}", stroke=nb, title_col=nb, sub_col=C_INK3, fs_t=(11.5 if standalone else 8.8), fs_s=8.0, sw=sw_lo, max_chars=max_ch_r))
        if has_right_br:
            out.append(_draw_right_bracket(rx_box + right_w + 3.0, row_ys[0], row_ys[-1]))

    if sim_disclosure and not standalone:
        out.append(
            f'<text x="{x + 14:.1f}" y="{y + h - 7:.1f}" fill="{C_WARN}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600">{_esc(_trunc(sim_disclosure, 96))}</text>'
        )
    return "\n".join(out)


def render_summary_card_svg(run: dict[str, Any]) -> str:
    """Render a deterministic 1200x675 pure-SVG benchmark summary card."""
    clean_run = schema_mod.sanitize_ips(run)
    topo = clean_run.get("topology") or {}
    model = topo.get("model") or {}
    nodes = [n for n in (topo.get("nodes") or []) if isinstance(n, dict)]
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
    raw_dn_lo = str(raw_drafter_name or "").lower()
    has_real_drafter = any(tok in raw_dn_lo for tok in ("mtp", "dspark", "dflash", "dfly", "speculator"))
    is_copy_drafter = bool(raw_drafter_name and "copy-drafter" in raw_dn_lo and not has_real_drafter)
    drafter_enabled = (bool(cfg.get("drafter_enabled")) or bool(drafter_obj)) and not is_copy_drafter
    drafter_name = None if is_copy_drafter else raw_drafter_name
    if drafter_name and "copy-drafter" in str(drafter_name).lower():
        drafter_name = re.sub(r"\s*\+\s*copy-drafter", "", str(drafter_name), flags=re.IGNORECASE).strip()
    drafter_block = None if is_copy_drafter else (drafter_obj.get("block") if drafter_obj else None)
    drafter_verify = None if is_copy_drafter else (drafter_obj.get("verify_block") if drafter_obj else None)

    opt_d = metrics.get("opt_in_drafter") if isinstance(metrics.get("opt_in_drafter"), dict) else None
    opt_c1 = (
        opt_d.get("c1")
        if (opt_d and isinstance(opt_d.get("c1"), dict) and (opt_d["c1"].get("code_tok_s") is not None or opt_d["c1"].get("pooled_tok_s") is not None))
        else None
    )
    use_opt_drafter = opt_c1 is not None

    if use_opt_drafter and opt_d is not None:
        raw_opt_name = str(opt_d.get("name") or "Adaptive DFlash2").strip()
        if "dflash2" in raw_opt_name.lower():
            drafter_pill = "Adaptive DFlash2"
        else:
            drafter_pill = re.sub(r"\s*\(opt-in\)\s*", "", raw_opt_name, flags=re.IGNORECASE).strip() or "Opt-in Drafter"
    elif drafter_enabled and drafter_name:
        dn = str(drafter_name)
        dn_lo = dn.lower()
        has_verify = bool(drafter_verify and f"b={drafter_verify}" in dn_lo)
        already_sized = (
            "block=" in dn_lo
            or (drafter_block is not None and (f"-{drafter_block}" in dn or f"×{drafter_block}" in dn or f"{drafter_block}l" in dn_lo))
        )
        if drafter_block and not already_sized:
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

    raw_mname = str(model.get("name") or clean_run.get("title") or "HybridAFD Run")
    model_id_str = str(model.get("id") or "")
    rel_m = re.search(r"-(\d{4})$", model_id_str)
    if rel_m and rel_m.group(1) != "1017" and not raw_mname.endswith(f"-{rel_m.group(1)}"):
        raw_mname = f"{raw_mname}-{rel_m.group(1)}"
    model_name = _trunc(_sandwich_label(raw_mname), 34)
    quant = _sandwich_label(str(model.get("quant") or "").strip())
    if quant.lower() == "unknown":
        quant = ""
    else:
        quant = re.sub(r"\s*\(group_size=[^)]+\)", "", quant, flags=re.IGNORECASE).strip()
        if drafter_pill:
            quant = re.sub(r"\s*\+\s*Official\s+MTP-\d+", "", quant, flags=re.IGNORECASE).strip()
        quant = re.sub(r"\s*\+\s*BF16\s+backbone\b", "", quant, flags=re.IGNORECASE).strip()
    date_str = _date_label(clean_run.get("timestamp_utc"))
    fid = _extract_fidelity(clean_run)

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

    # ── KPI 1: C=1 CODE DECODE (explicit Code / Math / Prose; promotes opt_in_drafter when present) ──
    active_c1 = opt_c1 if use_opt_drafter and opt_c1 is not None else c1
    c1_title = "C=1 CODE DECODE"
    c1_val = active_c1.get("code_tok_s")
    if c1_val is None and active_c1.get("decode_tok_s") is not None:
        c1_title = "C=1 DECODE"
        c1_val = active_c1.get("decode_tok_s")
    elif c1_val is None and active_c1.get("pooled_tok_s") is not None:
        c1_title = "C=1 DECODE"
        c1_val = active_c1.get("pooled_tok_s")

    if use_opt_drafter:
        d_tag = "Adaptive DFlash2" if "dflash2" in str((opt_d or {}).get("name") or "").lower() else (drafter_pill or "Opt-in Drafter")
    else:
        is_sa_copy = is_copy_drafter and str(cfg.get("execution_topology") or "").startswith("standalone")
        d_tag = drafter_pill or ("Copy-drafter decode" if is_sa_copy else "Undrafted decode")

    if active_c1.get("math_tok_s") is not None and active_c1.get("prose_tok_s") is not None:
        c1_sub = f"{d_tag} · Math {_fmt(active_c1['math_tok_s'], 1)} · Prose {_fmt(active_c1['prose_tok_s'], 1)}"
    elif active_c1.get("code_ttft_s") is not None:
        c1_sub = f"{d_tag} · {_fmt(float(active_c1['code_ttft_s']) * 1000.0, 0)} ms TTFT"
    else:
        c1_sub = d_tag

    n_prompts = len(active_c1.get("prompts") or c1.get("prompts") or {})
    if use_opt_drafter and (c1.get("code_tok_s") is not None or c1.get("pooled_tok_s") is not None):
        base_mtp = c1.get("code_tok_s") if c1.get("code_tok_s") is not None else c1.get("pooled_tok_s")
        base_off = c1.get("undrafted_pooled_tok_s") or c1.get("drafter_off_tok_s")
        if base_off is not None:
            c1_meta = f"MTP-1 Code {_fmt(base_mtp, 1)} · Undrafted {_fmt(base_off, 1)} tok/s"
        else:
            c1_meta = f"Bundled MTP-1 Code: {_fmt(base_mtp, 1)} tok/s"
    elif n_prompts:
        c1_meta = f"{n_prompts} C=1 prompts (code / math / prose)"
    else:
        c1_meta = "C=1 single-stream decode"

    # ── KPI 2: CONCURRENCY SCALING (always starts plot at C=1 when C=1 is available) ──
    raw_opt_conc = [
        r for r in ((opt_d.get("concurrency") or []) if (use_opt_drafter and opt_d) else [])
        if isinstance(r, dict) and _conc_agg(r) is not None
    ]
    raw_base_conc = [
        r for r in (metrics.get("concurrency") or [])
        if isinstance(r, dict) and _conc_agg(r) is not None
    ]
    opt_peak_agg = max((float(_conc_agg(r) or 0.0) for r in raw_opt_conc), default=-1.0)
    base_peak_agg = max((float(_conc_agg(r) or 0.0) for r in raw_base_conc), default=-1.0)
    if use_opt_drafter and raw_opt_conc and opt_peak_agg >= base_peak_agg:
        raw_conc = raw_opt_conc
        conc_mode_tag = "DF2" if "dflash2" in str((opt_d or {}).get("name") or "").lower() else "Opt"
        conc_c1_val = c1_val
    else:
        raw_conc = raw_base_conc if raw_base_conc else raw_opt_conc
        conc_mode_tag = "MTP-1" if (use_opt_drafter and raw_base_conc) else ""
        conc_c1_val = c1.get("pooled_tok_s") if (use_opt_drafter and raw_base_conc and c1.get("pooled_tok_s") is not None) else c1_val
    paired = clean_run.get("fingerprint_schema") == 2
    scaling = {}
    if paired and raw_conc:
        from bench.validate_receipts import concurrency_windows

        source = opt_d if raw_conc is raw_opt_conc else metrics
        scaling, _ = concurrency_windows(dict(clean_run, metrics=source))
        if not scaling:
            raise ValueError("Missing or inconsistent end-to-end and decode windows")
        conc_c1_val = scaling["c1"]["wall_tok_s"]
    dedup_conc: dict[int, dict[str, Any]] = {}
    for row in raw_conc:
        c_num = int(row.get("concurrency") or 0)
        if c_num <= 0:
            continue
        agg_val = float(_conc_agg(row) or 0.0)
        prev = dedup_conc.get(c_num)
        if prev is None or agg_val > float(prev["agg_tok_s"]):
            norm_row = dict(row)
            norm_row["agg_tok_s"] = agg_val
            dedup_conc[c_num] = norm_row
    conc_rows = [dedup_conc[k] for k in sorted(dedup_conc)]
    peak_c = max(conc_rows, key=lambda r: float(r["agg_tok_s"])) if conc_rows else None
    plot_conc_rows = list(conc_rows)
    if plot_conc_rows and int(plot_conc_rows[0]["concurrency"]) > 1 and conc_c1_val is not None:
        plot_conc_rows.insert(
            0,
            {"concurrency": 1, "agg_tok_s": float(conc_c1_val), "per_user_tok_s": float(conc_c1_val)},
        )
    if scaling:
        for point in plot_conc_rows:
            sample = scaling[f"c{point['concurrency']}"]
            point.update(agg_tok_s=sample["wall_tok_s"], decode_span=sample["decode_tok_s"])
    c2_val = peak_c["agg_tok_s"] if peak_c else None
    if peak_c:
        base_c1 = conc_c1_val or (conc_rows[0]["agg_tok_s"] if conc_rows and int(conc_rows[0].get("concurrency") or 0) == 1 else None)
        scale_txt = f" · {float(peak_c['agg_tok_s']) / float(base_c1):.2f}× vs C=1" if (base_c1 and float(base_c1) > 0) else ""
        mode_bit = f" {conc_mode_tag}" if conc_mode_tag else ""
        c2_sub = f"C=1 → C={peak_c['concurrency']}{mode_bit} agg{scale_txt}"
        pts_meta = _select_plot_points(plot_conc_rows, max_pts=4)
        pu_trail = " → ".join(
            _fmt(
                p.get("per_user_tok_s") if p.get("per_user_tok_s") is not None else float(p["agg_tok_s"]) / max(1, int(p["concurrency"])),
                1,
            )
            for p in pts_meta
        )
        c2_meta = f"Per-user: {pu_trail}" if len(f"Per-user: {pu_trail} tok/s") > 48 else f"Per-user: {pu_trail} tok/s"
        if scaling:
            point = scaling[f"c{peak_c['concurrency']}"]
            c2_sub = f"C={peak_c['concurrency']}{mode_bit} end-to-end · {point['wall_ratio']:.2f}× vs C=1"
            c2_meta = f"Decode {point['decode_tok_s']:.1f} tok/s · {point['decode_ratio']:.2f}× vs C=1"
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
        pf_mode_bit = " (MTP-1)" if use_opt_drafter else ""
        c3_sub = f"@ {lc_lbl} cold{pf_mode_bit}" + (f" · {_fmt(pf_ttft, 2)} s TTFT" if pf_ttft is not None else "")
        meta_bits: list[str] = []
        if warm_ttft is not None:
            meta_bits.append(f"Warm TTFT: {_fmt(warm_ttft, 2)} s")
        dec_val = dec_warm if dec_warm is not None else dec_cold
        if dec_val is not None and len(meta_bits) < 2:
            meta_bits.append(f"Decode: {_fmt(dec_val, 1)} tok/s")
        cap_proof = metrics.get("capacity_proof")
        if isinstance(cap_proof, dict) and cap_proof.get("context_tokens") and cap_proof.get("kv_alloc_gib") is not None:
            cp_k = int(round(int(cap_proof["context_tokens"]) / 1024))
            cap_bit = f"Cap {cp_k}K ({_fmt(cap_proof['kv_alloc_gib'], 1)}G KV)"
            if len(" · ".join(meta_bits + [cap_bit])) > 48 and len(meta_bits) >= 2:
                meta_bits = [meta_bits[0], cap_bit]
            else:
                meta_bits.append(cap_bit)
        c3_meta = " · ".join(meta_bits) if meta_bits else f"{_fmt(hi_lc.get('prompt_tokens'), 0)} prompt tokens"
    else:
        c3_hero, c3_unit = "—", ""
        c3_sub = "Long-context sweep not in receipt"
        c3_meta = f"Max context: {_fmt(cfg.get('max_context'), 0)} tok" if cfg.get("max_context") else "Short-context receipt"

    # ── Workload Bars (pure magenta token ramp — explicit C=1 Code / Math / Prose) ──
    bars: list[tuple[str, float, str]] = []
    if active_c1.get("code_tok_s") is not None:
        bars.append(("C=1 Code", float(active_c1["code_tok_s"]), C_MAG_4))
    if active_c1.get("math_tok_s") is not None:
        bars.append(("C=1 Math", float(active_c1["math_tok_s"]), C_MAG_3))
    if active_c1.get("prose_tok_s") is not None:
        bars.append(("C=1 Prose", float(active_c1["prose_tok_s"]), C_MAG_2))
    if not bars and active_c1.get("pooled_tok_s") is not None:
        bars.append(("C=1 Decode", float(active_c1["pooled_tok_s"]), C_MAG_4))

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

    # ── Verification Seal (with Empirical Roofline & SIM-cap checks) ──
    p_status = str(parity.get("status") or "unverified").lower()
    p_matched = parity.get("matched")
    p_shas = len(parity.get("sha256_map") or {})
    swap_mb = mem.get("swap_mb")
    swap_note = " · 0 MB Δswap" if (swap_mb is not None and float(swap_mb) == 0.0) else ""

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
        seal_text = f"✕ ROOFLINE FAIL{rf_suffix}"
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

    # Single-line non-redundant top-right pills (Date, Standalone, SIM disclosure, Power/Clock only — never wraps!)
    is_standalone_mode = (
        (not ta["workers"])
        and str((clean_run.get("config") or {}).get("execution_topology") or "").startswith("standalone")
    )
    is_standalone_mac = is_standalone_mode and str((nodes[0].get("kind") if nodes else "") or "").lower() == "metal"
    rx_cursor = 1160.0
    if date_str:
        p_svg, pw = _pill_svg(rx_cursor, 35, date_str, fg=C_INK3, border=C_LINE, bg=C_SCREEN, font_size=10.4, height=21.0, align_right=True)
        parts.append(p_svg)
        rx_cursor -= pw + 6.0
    if is_standalone_mode:
        sa_fg = C_VIOLET_T if is_standalone_mac else C_GREEN_T
        sa_bd = "rgba(170,165,255,0.52)" if is_standalone_mac else "rgba(180,240,78,0.48)"
        sa_bg = "rgba(125,119,242,0.14)" if is_standalone_mac else "rgba(118,167,19,0.14)"
        p_svg, pw = _pill_svg(rx_cursor, 35, "STANDALONE", fg=sa_fg, border=sa_bd, bg=sa_bg, font_size=10.4, height=21.0, align_right=True)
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
    hw_spans = [f'<tspan fill="{C_VIOLET_T if is_standalone_mac else C_GREEN_T}">{_esc(hw_c_disp)}</tspan>']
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

    # ── 3 Hero KPI Boxes (y=137..262, h=125; or y=135..247, h=112 when Option 1 fidelity strip is active) ──
    if fid is not None:
        kpi_y, kpi_h = 135, 112
        kpi_ty, kpi_vy, kpi_sy, kpi_my = 156, 199, 220, 237
        kpi_vfs, kpi_ufs, kpi_sfs, kpi_mfs = "39", "16", "11.8", "10.2"
        mid_y, mid_h = 309, 152
        bp_y, bp_h = 469.0, 96.0
        mem_y, seal_y = 573, 576
        footer_line_y, footer_text_y = 627, 641
    else:
        kpi_y, kpi_h = 137, 125
        kpi_ty, kpi_vy, kpi_sy, kpi_my = 161, 209, 232, 250
        kpi_vfs, kpi_ufs, kpi_sfs, kpi_mfs = "43", "17", "12", "10.5"
        mid_y, mid_h = 274, 180
        bp_y, bp_h = 466.0, 102.0
        mem_y, seal_y = 580, 583
        footer_line_y, footer_text_y = 632, 646

    kpi_specs = [
        (40, C_MAG_4, c1_title, _fmt(c1_val, 1) if c1_val is not None else "—", "tok/s" if c1_val is not None else "", c1_sub, c1_meta),
        (418, C_MAG_3, "CONCURRENCY SCALING", _fmt(c2_val, 1) if c2_val is not None else "—", "tok/s" if c2_val is not None else "", c2_sub, c2_meta),
        (796, C_CYAN, "COLD / WARM PREFILL", c3_hero, c3_unit, c3_sub, c3_meta),
    ]
    for bx, accent, k_title, k_val, k_unit, k_sub, k_meta in kpi_specs:
        parts.append(
            f'<rect x="{bx}" y="{kpi_y}" width="364" height="{kpi_h}" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
            f'<rect x="{bx}" y="{kpi_y}" width="364" height="3" rx="1.5" fill="{accent}"/>'
            f'<text x="{bx + 18}" y="{kpi_ty}" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.5">{_esc(k_title)}</text>'
            f'<text x="{bx + 18}" y="{kpi_vy}" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="{kpi_vfs}" font-weight="700">{_esc(k_val)}'
            + (f'<tspan dx="8" fill="{accent}" font-family="{FONT_LAB}" font-size="{kpi_ufs}" font-weight="700" letter-spacing="1">{_esc(k_unit)}</tspan>' if k_unit else "")
            + "</text>"
            f'<text x="{bx + 18}" y="{kpi_sy}" fill="{C_INK2}" font-family="{FONT_UI}" font-size="{kpi_sfs}" font-weight="600">{_esc(_trunc(k_sub, 44))}</text>'
            f'<text x="{bx + 18}" y="{kpi_my}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="{kpi_mfs}">{_esc(_trunc(k_meta, 48))}</text>'
        )

    # ── Optional Option 1 Inline Fidelity Strip (y=255..301, h=46) ──
    if fid is not None:
        parts.append(_render_inline_fidelity_strip(fid, x=40.0, y=255.0, w=1120.0, h=46.0))

    # ── 50/50 Split Middle Band ──
    if len(plot_conc_rows) >= 2:
        parts.append(_render_workload_bars(bars[:5], x=40, y=mid_y, w=552, h=mid_h))
        parts.append(_render_concurrency_chart(plot_conc_rows, x=608, y=mid_y, w=552, h=mid_h, mode_tag=conc_mode_tag))
    elif len(lc_rows) >= 2:
        parts.append(_render_workload_bars(bars[:5], x=40, y=mid_y, w=552, h=mid_h))
        parts.append(_render_long_context_chart(lc_rows, x=608, y=mid_y, w=552, h=mid_h))
    else:
        parts.append(_render_workload_bars(bars[:5], x=40, y=mid_y, w=1120, h=mid_h))

    # ── 50/50 Direction D + V1 Blueprint Band ──
    parts.append(_render_direction_d_split_box(topo, ta, node_colors, feat_pills, x=40.0, y=bp_y, w=552.0, h=bp_h))
    parts.append(_render_cluster_fabric_graph_box(topo, ta, node_colors, sim_disclosure, x=608.0, y=bp_y, w=552.0, h=bp_h))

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
                    f'<rect x="{mx:.1f}" y="{mem_y}" width="{each_w:.1f}" height="46" rx="4" fill="{C_SCREEN}" stroke="{C_FAULT if over0 else C_LINE}" stroke-width="1"/>'
                    f'<text x="{mx + 10:.1f}" y="{mem_y + 13}" fill="{C_VIOLET_T}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{_esc(lbl)}</text>'
                    f'<text x="{mx + each_w - 10:.1f}" y="{mem_y + 13}" text-anchor="end" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="9.5">{_esc(_fmt(measured_twin, 1))} GiB wired</text>'
                    f'<text x="{mx + 10:.1f}" y="{mem_y + 26.5}" fill="{tag0_col}" font-family="{FONT_MONO}" font-size="9" font-weight="700">{_esc(lbl0)}</text>'
                    f'<rect x="{trk_x:.1f}" y="{mem_y + 19.5}" width="{trk_w:.1f}" height="6" rx="2" fill="rgba(255,255,255,0.08)"/>'
                    f'<rect x="{trk_x:.1f}" y="{mem_y + 19.5}" width="{f0_w:.1f}" height="6" rx="2" fill="{bar0_col}"/>'
                    f'<text x="{mx + each_w - 10:.1f}" y="{mem_y + 26.5}" text-anchor="end" fill="{C_FAULT if over0 else C_INK2}" font-family="{FONT_MONO}" font-size="9">{_esc(stat0_txt)}</text>'
                    f'<text x="{mx + 10:.1f}" y="{mem_y + 39.5}" fill="{C_CYAN}" font-family="{FONT_MONO}" font-size="9" font-weight="700">{_esc(lbl1)}</text>'
                    f'<rect x="{trk_x:.1f}" y="{mem_y + 32.5}" width="{trk_w:.1f}" height="6" rx="2" fill="rgba(255,255,255,0.08)"/>'
                    f'<rect x="{trk_x:.1f}" y="{mem_y + 32.5}" width="{f1_w:.1f}" height="6" rx="2" fill="{C_CYAN}" fill-opacity="0.82"/>'
                    f'<text x="{mx + each_w - 10:.1f}" y="{mem_y + 39.5}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9">{_esc(stat1_txt)}</text>'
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
                if len(lbl) > max_lbl_chars and "SIM RTX " in lbl:
                    lbl = lbl.replace("SIM RTX ", "SIM ")
                if len(lbl) > max_lbl_chars and lbl.startswith("sim-"):
                    lbl = lbl[4:]
                lbl_disp = _trunc(lbl, max_lbl_chars)
                parts.append(
                    f'<rect x="{mx:.1f}" y="{mem_y}" width="{each_w:.1f}" height="46" rx="4" fill="{C_SCREEN}" stroke="{C_FAULT if over_sim_cap else C_LINE}" stroke-width="1"/>'
                    f'<text x="{mx + 12:.1f}" y="{mem_y + 18}" fill="{accent}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700">{_esc(lbl_disp)}</text>'
                    f'<text x="{mx + each_w - 12:.1f}" y="{mem_y + 18}" text-anchor="end" fill="{C_FAULT if over_sim_cap else C_INK2}" font-family="{FONT_MONO}" font-size="10.0">{_esc(val_txt)}</text>'
                    f'<rect x="{mx + 12:.1f}" y="{mem_y + 28}" width="{bar_inner_w:.1f}" height="6" rx="2" fill="rgba(255,255,255,0.08)"/>'
                    f'<rect x="{mx + 12:.1f}" y="{mem_y + 28}" width="{fill_w:.1f}" height="6" rx="2" fill="{bar_col}"/>'
                )
            mx += each_w + gap

    if swap_mb is not None and mx + swap_box_w <= seal_x - 10:
        swap_col = C_FAULT if float(swap_mb) > 0 else C_GREEN_T
        swap_title = "MAC ΔSWAP" if any(n.get("kind") == "metal" for n in nodes) else "HOST ΔSWAP"
        parts.append(
            f'<rect x="{mx:.1f}" y="{mem_y}" width="{swap_box_w:.1f}" height="46" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
            f'<text x="{mx + swap_box_w / 2:.1f}" y="{mem_y + 19}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="10" font-weight="700" letter-spacing="1.2">{swap_title}</text>'
            f'<text x="{mx + swap_box_w / 2:.1f}" y="{mem_y + 37}" text-anchor="middle" fill="{swap_col}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{_esc(_fmt(swap_mb, 2))} MB</text>'
        )

    # ── Bottom-Right Verification Seal ──
    parts.append(
        f'<rect x="{seal_x:.1f}" y="{seal_y}" width="{seal_w:.1f}" height="40" rx="4" fill="{seal_bg}" stroke="{seal_bd}" stroke-width="1.2"/>'
        f'<text x="{seal_x + seal_w / 2:.1f}" y="{seal_y + 25}" text-anchor="middle" fill="{seal_fg}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{_esc(seal_text)}</text>'
    )

    # ── Footer Attribution Strip (matches promo cards) ──
    parts.append(
        f'<line x1="40" y1="{footer_line_y}" x2="1160" y2="{footer_line_y}" stroke="{C_LINE}" stroke-width="1"/>'
        f'<text x="40" y="{footer_text_y}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.5">HybridAFD · Attention-FFN Disaggregation · Roofline-Verified Receipt</text>'
        f'<text x="1160" y="{footer_text_y}" text-anchor="end" fill="{C_CYAN}" font-family="{FONT_MONO}" font-size="11.2" font-weight="600">{_esc(f"{REPO_URL}  ·  {HANDLE}")}</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_fabric_svg(run: dict[str, Any]) -> str:
    """Render a standalone, high-legibility Option B pure-SVG Cluster Fabric Graph (`564x120`) for table headers."""
    clean_run = schema_mod.sanitize_ips(run)
    topo = clean_run.get("topology") or {}
    nodes = [n for n in (topo.get("nodes") or []) if isinstance(n, dict)]
    rig = clean_run.get("rig") or {}
    node_colors = _node_silicon_colors(nodes)
    ta = _analyze_topology(clean_run)

    title = str(rig.get("short_name") or rig.get("name") or "Cluster Fabric Graph")
    inner = _render_cluster_fabric_graph_box(
        topo,
        ta,
        node_colors,
        sim_disclosure=None,
        x=4.0,
        y=4.0,
        w=556.0,
        h=112.0,
        standalone=True,
    )
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="564" height="120" viewBox="0 0 564 120" role="img" aria-label="{_esc(title)} Cluster Fabric Graph">',
        f'<rect width="564" height="120" rx="8" fill="{C_PLANE}"/>',
        inner,
        "</svg>",
    ]) + "\n"


def _fidelity_arm_labels(clean_run: dict[str, Any], fid: dict[str, Any]) -> tuple[str, str, str, str]:
    """Return (model_display, arm_display, arm_short, sub_tag) with 'Sandwich' naming and zero ellipsis."""
    topo = clean_run.get("topology") or {}
    model = topo.get("model") or {}
    pl = topo.get("placement") or {}
    rig = clean_run.get("rig") or {}
    cfg = clean_run.get("config") or {}
    is_ref = _fidelity_is_reference(fid)

    model_disp = _no_ellipsis(_sandwich_label(str(model.get("name") or clean_run.get("model_name") or "Model")), 36)
    explicit_arm = clean_run.get("arm_label") or fid.get("arm_label")
    quant = _no_ellipsis(_sandwich_label(str(model.get("quant") or "").strip()), 28)
    if quant.lower() == "unknown":
        quant = ""
    else:
        quant = re.sub(r"\s*\(group_size=[^)]+\)", "", quant, flags=re.IGNORECASE).strip()
    if not quant:
        prov = clean_run.get("provenance") if isinstance(clean_run.get("provenance"), dict) else {}
        eng = clean_run.get("engine") if isinstance(clean_run.get("engine"), dict) else {}
        rc = ((clean_run.get("metrics") or {}).get("run_config") or {}) if isinstance(clean_run.get("metrics"), dict) else {}
        local_q = str(pl.get("local_quant") or model.get("quant_family") or clean_run.get("quant_family") or "").strip().upper()
        remote_q = str(
            pl.get("remote_quant")
            or model.get("remote_quant_family")
            or prov.get("remote_quant_family")
            or rc.get("remote_quant")
            or eng.get("remote_quant")
            or ""
        ).strip().upper()
        if local_q and remote_q and local_q != remote_q:
            quant = f"{local_q}+{remote_q}"
        elif local_q:
            quant = local_q

    eng_d = clean_run.get("engine") if isinstance(clean_run.get("engine"), dict) else {}
    rc_d = ((clean_run.get("metrics") or {}).get("run_config") or {}) if isinstance(clean_run.get("metrics"), dict) else {}
    k_val = pl.get("local_layers")
    if k_val is None:
        k_val = rc_d.get("local_layers") if rc_d.get("local_layers") is not None else eng_d.get("local_layers")
    spec = str(pl.get("spec") or cfg.get("split_label") or "").strip()
    mask_hex = str(
        pl.get("local_layer_mask")
        or cfg.get("local_layer_mask")
        or rc_d.get("local_layer_mask")
        or eng_d.get("local_layer_mask")
        or ""
    ).strip()
    if not mask_hex:
        m_hex = re.search(r"0x[0-9a-fA-F]+", spec)
        if m_hex:
            mask_hex = m_hex.group(0)

    rig_short = _no_ellipsis(_sandwich_label(str(rig.get("short_name") or rig.get("name") or "")), 26)
    sim_obj = rig.get("simulated") if isinstance(rig.get("simulated"), dict) else None
    sim_tag = ""
    if sim_obj and sim_obj.get("target"):
        sim_t = _no_ellipsis(str(sim_obj["target"]).replace("NVIDIA ", "").replace("RTX ", ""), 14)
        sim_tag = f"sim-{sim_t}"

    if explicit_arm:
        arm_disp = _no_ellipsis(_sandwich_label(str(explicit_arm)), 36)
    else:
        nodes = [n for n in (topo.get("nodes") or []) if isinstance(n, dict)]
        is_standalone = len(nodes) <= 1 or (k_val == 0 and "standalone" in rig_short.lower())
        is_sandwich = (
            "sandwich" in quant.lower()
            or "sandwich" in str(clean_run.get("id") or "").lower()
            or "sandwich" in str(clean_run.get("title") or "").lower()
            or "knapsack" in str(clean_run.get("id") or "").lower()
            or "knapsack" in str(clean_run.get("title") or "").lower()
            or (str(pl.get("policy") or "").lower() in ("bitmask", "mask"))
            or bool(mask_hex)
        )
        ref_q = quant or "BF16"
        if is_ref:
            k_part = f" (K={int(k_val)})" if k_val is not None else ""
            arm_disp = f"100% {ref_q} {'Standalone' if is_standalone else 'Hybrid'}{k_part}"
        elif is_standalone:
            q_part = quant or "Quantized"
            k_part = f" K={int(k_val)}" if (k_val is not None and int(k_val) > 0 and ("+" in q_part or is_sandwich)) else ""
            sw_part = " Sandwich" if (("+" in q_part or is_sandwich) and "sandwich" not in q_part.lower()) else ""
            arm_disp = _no_ellipsis(f"Standalone {q_part}{k_part}{sw_part}", 36)
        else:
            q_part = f" {quant}" if quant else ""
            k_part = f" K={int(k_val)}" if k_val is not None else ""
            sw_part = " Sandwich" if (is_sandwich and "sandwich" not in quant.lower()) else ""
            arm_disp = _no_ellipsis(f"Hybrid{q_part}{k_part}{sw_part}", 36)

    # Compact arm_short for scatter/bars (word-safe, zero dangling parens)
    arm_short = _no_ellipsis(
        arm_disp.replace("Hybrid ", "").replace("Official ", "").replace("100% ", ""),
        24,
    )

    # Sub-tag: REF / bitmask / sim + K / rig
    sub_bits: list[str] = []
    if is_ref:
        sub_tag = "REF"
    else:
        if sim_tag:
            sub_bits.append(sim_tag)
        if mask_hex:
            sub_bits.append(mask_hex)
        elif k_val is not None:
            sub_bits.append(f"K={int(k_val)}")
        if not sub_bits and rig_short:
            sub_bits.append(_no_ellipsis(rig_short, 22))
        sub_tag = _no_ellipsis(" · ".join(sub_bits) or "Evaluated", 26)

    return model_disp, arm_disp, arm_short, sub_tag


def _fidelity_arm_speed_and_kv(clean_run: dict[str, Any]) -> tuple[float | None, str, str]:
    """Return (speed_tok_s, speed_axis_tag, kv_tag) for Pareto plotting."""
    mt = clean_run.get("metrics") if isinstance(clean_run.get("metrics"), dict) else {}
    cfg = clean_run.get("config") if isinstance(clean_run.get("config"), dict) else {}

    speed_val: float | None = None
    speed_tag = "C=1"
    peak_c = _pick_peak_conc(mt)
    if peak_c and peak_c.get("agg_tok_s") is not None:
        speed_val = float(peak_c["agg_tok_s"])
        speed_tag = f"C={int(peak_c.get('concurrency') or 1)}"
    else:
        c1 = mt.get("c1") if isinstance(mt.get("c1"), dict) else {}
        for k in ("pooled_tok_s", "code_tok_s", "decode_tok_s"):
            if c1.get(k) is not None:
                speed_val = float(c1[k])
                speed_tag = "C=1"
                break

    kv_tag = str(clean_run.get("kv_label") or "").strip()
    if not kv_tag:
        slots = cfg.get("max_slots")
        ctx = cfg.get("max_context")
        if slots and ctx:
            ctx_k = int(round(float(ctx) / 1024.0))
            kv_tag = f"{int(slots)}×{ctx_k}K"
        elif ctx:
            ctx_k = int(round(float(ctx) / 1024.0))
            kv_tag = f"{ctx_k}K ctx"
    return speed_val, speed_tag, _no_ellipsis(kv_tag, 14)


def render_fidelity_card_svg(run: dict[str, Any]) -> str:
    """Render a deterministic 1200x420 per-arm Companion Fidelity & Accuracy Card SVG (zero ellipsis)."""
    clean_run = schema_mod.sanitize_ips(run)
    fid = _extract_fidelity(clean_run)
    if fid is None:
        raise ValueError("Receipt does not contain metrics.fidelity data")

    kl = fid.get("kl") if isinstance(fid.get("kl"), dict) else None
    st2 = fid.get("stage2") if isinstance(fid.get("stage2"), dict) else None
    benches = st2.get("benchmarks") if (st2 and isinstance(st2.get("benchmarks"), dict) and st2["benchmarks"]) else None
    is_ref = _fidelity_is_reference(fid)
    min_p, min_p_is_holm = _fidelity_min_p(st2) if st2 else (None, False)
    s2_verdict = str((st2 or {}).get("verdict") or "").strip().lower()

    model_disp, arm_disp, arm_short, sub_tag = _fidelity_arm_labels(clean_run, fid)
    date_str = _date_label(clean_run.get("timestamp_utc"))
    ref_label = _no_ellipsis(
        _sandwich_label(
            str(
                (kl or {}).get("reference_label")
                or (st2 or {}).get("reference_label")
                or "100% BF16 Reference"
            )
        ),
        34,
    )
    ref_short = "BF16" if "bf16" in ref_label.lower() else _no_ellipsis(ref_label, 14)
    tm_raw = str((st2 or {}).get("thinking_mode") or "").strip().lower()
    tm_pill = "THINKING: ON" if tm_raw == "on" else ("THINKING: OFF" if tm_raw == "off" else "")

    headline = f"{model_disp} · {arm_disp}"
    if sub_tag and sub_tag != "REF" and sub_tag.lower() not in headline.lower() and len(f"{headline} ({sub_tag})") <= 66:
        headline = f"{headline} ({sub_tag})"
    h_fs = 26 if len(headline) <= 44 else (22 if len(headline) <= 56 else (18 if len(headline) <= 72 else 16))

    w_card, h_card = 1200, 420
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_card}" height="{h_card}" viewBox="0 0 {w_card} {h_card}" role="img" aria-label="{_esc(headline)} Fidelity Card">',
        "<defs>",
        '  <radialGradient id="gl" cx="0.06" cy="0.02" r="0.65"><stop offset="0" stop-color="#76A713" stop-opacity="0.14"/><stop offset="1" stop-color="#76A713" stop-opacity="0"/></radialGradient>',
        '  <radialGradient id="gr" cx="0.96" cy="0.02" r="0.65"><stop offset="0" stop-color="#7D77F2" stop-opacity="0.14"/><stop offset="1" stop-color="#7D77F2" stop-opacity="0"/></radialGradient>',
        '  <linearGradient id="magArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FF6FB9" stop-opacity="0.34"/><stop offset="1" stop-color="#DB43A3" stop-opacity="0.02"/></linearGradient>',
        '  <linearGradient id="cyanArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#5FD7E6" stop-opacity="0.28"/><stop offset="1" stop-color="#5FD7E6" stop-opacity="0.02"/></linearGradient>',
        "</defs>",
        f'<rect width="{w_card}" height="{h_card}" fill="{C_PLANE}"/>',
        f'<rect width="{w_card}" height="{h_card}" fill="url(#gl)"/>',
        f'<rect width="{w_card}" height="{h_card}" fill="url(#gr)"/>',
        f'<rect x="20" y="20" width="1160" height="380" rx="6" fill="{C_PANEL}" stroke="{C_LINE}" stroke-width="1"/>',
        f'<path d="M20 34 V20 H34 M1166 20 H1180 V34 M20 386 V400 H34 M1166 400 H1180 V386" fill="none" stroke="{C_LINE2}" stroke-width="1.5"/>',
        '<svg x="38" y="34" width="31" height="24" viewBox="0 0 36 28">',
        f'  <rect x="2.5" y="3.5" width="8.5" height="9" rx="1.2" fill="none" stroke="{C_GREEN_T}" stroke-width="2.0"/>',
        f'  <rect x="2.5" y="15.5" width="8.5" height="9" rx="1.2" fill="none" stroke="{C_CYAN}" stroke-width="2.0"/>',
        f'  <path d="M12.5 11 H17.5 M12.5 17 H17.5" stroke="{C_WIRE_T}" stroke-width="2.1" stroke-linecap="round"/>',
        f'  <rect x="19" y="3.5" width="14.5" height="21" rx="2.0" fill="none" stroke="{C_VIOLET_T}" stroke-width="2.0"/>',
        f'  <rect x="22.5" y="19.5" width="4.5" height="1.8" rx="0.9" fill="{C_VIOLET_T}"/>',
        f'  <circle cx="30" cy="20.4" r="1.1" fill="{C_VIOLET_T}"/>',
        "</svg>",
        f'<text x="78" y="51" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="16" font-weight="700" letter-spacing="0.6">HybridAFD  ·  Fidelity &amp; Accuracy Card</text>',
    ]

    # Top-right pills
    rx_cur = 1160.0
    if date_str:
        p_svg, pw = _pill_svg(rx_cur, 35.0, date_str, fg=C_INK3, border=C_LINE, bg=C_SCREEN, font_size=10.4, height=21.0, align_right=True)
        parts.append(p_svg)
        rx_cur -= pw + 6.0
    if tm_pill:
        p_svg, pw = _pill_svg(rx_cur, 35.0, tm_pill, fg=C_CYAN, border="rgba(95,215,230,0.45)", bg="rgba(95,215,230,0.10)", font_size=10.4, height=21.0, align_right=True)
        parts.append(p_svg)
        rx_cur -= pw + 6.0
    if is_ref:
        p_svg, pw = _pill_svg(rx_cur, 35.0, "BF16 REFERENCE", fg=C_GREEN_T, border="rgba(180,240,78,0.48)", bg="rgba(118,167,19,0.14)", font_size=10.4, height=21.0, align_right=True)
        parts.append(p_svg)

    parts.append(
        f'<text x="40" y="88" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="{h_fs}" font-weight="700" letter-spacing="0.3">{_esc(headline)}</text>'
        f'<text x="1160" y="84" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="11">Reference: {_esc(ref_label)}</text>'
        f'<line x1="40" y1="102" x2="1160" y2="102" stroke="{C_LINE}" stroke-width="1"/>'
    )

    # ── Left Card: Stage 1 KL Divergence (x=40, y=114, w=364, h=222) ──
    kl_accent = C_GREEN_T if is_ref else C_CYAN
    parts.append(
        f'<rect x="40.0" y="114.0" width="364.0" height="222.0" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
        f'<rect x="40.0" y="114.0" width="364.0" height="3" rx="1.5" fill="{kl_accent}"/>'
    )
    if kl is not None and kl.get("mean_kl") is not None:
        mean_kl = float(kl["mean_kl"])
        vocab = kl.get("vocab_size")
        method = _no_ellipsis(_sandwich_label(str(kl.get("method") or "")))
        is_top_k_kl = (not (isinstance(vocab, int) and vocab >= 1000)) and ("top" in method.lower())
        kl_hdr_base = "STAGE 1 · KL DIVERGENCE" if is_top_k_kl else "STAGE 1 · FULL-VOCAB KL"
        vocab_sfx = f" ({round(int(vocab) / 1000.0)}K FP64)" if (isinstance(vocab, int) and vocab >= 1000) else (f" ({_no_ellipsis(method, 18)})" if method else "")
        top1 = kl.get("top1_agreement_pct") if kl.get("top1_agreement_pct") is not None else kl.get("top1_pct")
        dp = float(kl["delta_pct"]) if kl.get("delta_pct") is not None else None
        comp_lbl = _no_ellipsis(_sandwich_label(str(kl.get("comparison_label") or "Baseline Quant")), 20)
        comp_kl: float | None = None
        if kl.get("comparison_kl") is not None:
            comp_kl = float(kl["comparison_kl"])
        elif dp is not None and not is_ref and mean_kl > 0.0 and (1.0 + dp / 100.0) > 0.05:
            comp_kl = mean_kl / (1.0 + dp / 100.0)

        parts.append(
            f'<text x="58.0" y="139.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.5">{_esc(kl_hdr_base)}{_esc(vocab_sfx)}</text>'
            f'<text x="58.0" y="190.0" fill="{kl_accent}" font-family="{FONT_FIG}" font-size="44" font-weight="700">{mean_kl:.4f}'
            f'<tspan dx="8" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="16">nats</tspan></text>'
        )
        if top1 is not None:
            parts.append(
                f'<text x="58.0" y="218.0" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="13.5" font-weight="700">Top-1 Agreement: {float(top1):.2f}%</text>'
            )
        elif kl.get("tokens_evaluated"):
            parts.append(
                f'<text x="58.0" y="218.0" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="13.0" font-weight="700">{int(kl["tokens_evaluated"]):,} Tokens Evaluated</text>'
            )
        else:
            parts.append(
                f'<text x="58.0" y="218.0" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="13.0" font-weight="700">{"Exact Reference Distribution" if is_ref else "Paired Teacher-Forced KL"}</text>'
            )

        if is_ref:
            sub_kl = "Zero-divergence full-precision reference"
        elif dp is not None:
            sub_kl = f"−{abs(dp):.1f}% lower KL than {comp_lbl}" if dp < 0 else f"+{dp:.1f}% KL vs {comp_lbl}"
        elif kl.get("tokens_evaluated"):
            sub_kl = f"{int(kl['tokens_evaluated']):,} paired tokens vs {ref_short}"
        else:
            sub_kl = f"Paired full-vocab KL vs {ref_short}"
        parts.append(
            f'<text x="58.0" y="237.0" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.2">{_esc(_no_ellipsis(sub_kl, 44))}</text>'
        )

        # Up to 3 comparison bars
        bar_rows: list[tuple[str, float, str]] = [(f"{ref_short} Reference", 0.0, C_GREEN_T)]
        if not is_ref:
            bar_rows.append((_no_ellipsis(arm_short, 16), mean_kl, C_CYAN))
        if comp_kl is not None and not is_ref:
            bar_rows.append((_no_ellipsis(comp_lbl, 16), comp_kl, C_WARN))
        bar_max = max([r[1] for r in bar_rows] + [0.005]) * 1.45
        for idx_b, (blbl, bval, bcol) in enumerate(bar_rows):
            by = 260.0 + idx_b * 24.0
            bw = 3.0 if bval <= 0.0 else max(4.0, min(178.0, (bval / bar_max) * 178.0))
            parts.append(
                f'<text x="58.0" y="{by + 9.0:.1f}" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="9.6">{_esc(_no_ellipsis(blbl, 16))}</text>'
                f'<rect x="163.0" y="{by:.1f}" width="178.0" height="10" rx="2" fill="rgba(255,255,255,0.06)"/>'
                f'<rect x="163.0" y="{by:.1f}" width="{bw:.1f}" height="10" rx="2" fill="{bcol}"/>'
                f'<text x="386.0" y="{by + 9.0:.1f}" text-anchor="end" fill="{bcol}" font-family="{FONT_MONO}" font-size="10.0" font-weight="700">{bval:.4f}</text>'
            )
    else:
        parts.append(
            f'<text x="58.0" y="139.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.5">STAGE 1 · FULL-VOCAB KL</text>'
            f'<text x="58.0" y="215.0" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="12.0" font-weight="600">Stage 1 KL not recorded in receipt</text>'
            f'<text x="58.0" y="238.0" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.2">Stage 2 paired accuracy results shown at right</text>'
        )

    # ── Right Card: Stage 2 Accuracy or Stage 1 Detail Panel (x=420, y=114, w=740, h=222) ──
    rows_have_holm = bool(benches) and any(
        isinstance(b, dict) and (b.get("holm_p") is not None or b.get("mcnemar_holm_p") is not None)
        for b in benches.values()
    )
    rows_have_raw_only = bool(benches) and any(
        isinstance(b, dict)
        and b.get("holm_p") is None
        and b.get("mcnemar_holm_p") is None
        and b.get("mcnemar_p") is not None
        for b in benches.values()
    )
    rows_all_holm = rows_have_holm and not rows_have_raw_only
    s2_accent = (
        C_WARN
        if ((min_p is not None and min_p < 0.05) or s2_verdict == "degraded")
        else (C_GREEN_T if (benches and (is_ref or s2_verdict == "non_inferior")) else C_CYAN)
    )
    p_col_hdr = "HOLM p" if rows_all_holm else "McNEMAR p"
    p_method_lbl = "Holm-McNemar p" if rows_all_holm else "Paired McNemar p"
    parts.append(
        f'<rect x="420.0" y="114.0" width="740.0" height="222.0" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
        f'<rect x="420.0" y="114.0" width="740.0" height="3" rx="1.5" fill="{s2_accent}"/>'
    )

    ci_halves: list[float] = []
    if benches:
        parts.append(
            f'<text x="438.0" y="139.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.5">STAGE 2 ACCURACY (STANDARD SUITE · PAIRED vs {_esc(ref_short.upper())})</text>'
            f'<text x="1142.0" y="139.0" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.0">Wilson 95% CI · {_esc(p_method_lbl)}</text>'
            f'<text x="438.0" y="162.0" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">BENCHMARK</text>'
            f'<text x="605.0" y="162.0" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">SCORE &amp; 95% CI (| = {_esc(ref_short.upper())} REF)</text>'
            f'<text x="875.0" y="162.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">SCORE</text>'
            f'<text x="950.0" y="162.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">PASSED</text>'
            f'<text x="1015.0" y="162.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">Δ vs {_esc(ref_short.upper())}</text>'
            f'<text x="1080.0" y="162.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">±95% CI</text>'
            f'<text x="1142.0" y="162.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">{_esc(p_col_hdr)}</text>'
            f'<line x1="438.0" y1="169.0" x2="1142.0" y2="169.0" stroke="{C_LINE}" stroke-width="1"/>'
        )
        bench_items = list(benches.items())[:5]
        n_rows = len(bench_items)
        row_pitch = 36.0 if n_rows <= 4 else 30.0
        row_y0 = 188.0 if n_rows <= 4 else 185.0
        for idx_r, (bkey, brow) in enumerate(bench_items):
            if not isinstance(brow, dict):
                continue
            ry = row_y0 + idx_r * row_pitch
            bname = _bench_display_name(bkey)
            passed = int(brow.get("passed") or 0)
            n_tot = int(brow.get("n") or 0)
            pct = float(brow.get("pct") or 0.0)
            delta_raw = brow.get("delta_vs_ref_pp")
            ref_pct_raw = brow.get("ref_pct")
            if ref_pct_raw is None and delta_raw is not None:
                ref_pct_val: float | None = pct - float(delta_raw)
            elif ref_pct_raw is not None:
                ref_pct_val = float(ref_pct_raw)
            else:
                ref_pct_val = None

            if brow.get("ci95_half_pp") is not None:
                half_pp = float(brow["ci95_half_pp"])
                ci_lo = max(0.0, pct - half_pp)
                ci_hi = min(100.0, pct + half_pp)
            elif brow.get("wilson_ci95_pp") is not None:
                half_pp = float(brow["wilson_ci95_pp"])
                ci_lo = max(0.0, pct - half_pp)
                ci_hi = min(100.0, pct + half_pp)
            else:
                ci_lo, ci_hi, half_pp = _wilson_ci95_pct(passed, n_tot)
            if half_pp > 0.0:
                ci_halves.append(half_pp)

            bar_x = 605.0
            bar_w = 200.0
            fill_w = max(2.0, min(bar_w, (pct / 100.0) * bar_w))
            w_x0 = bar_x + (ci_lo / 100.0) * bar_w
            w_x1 = bar_x + (ci_hi / 100.0) * bar_w
            bar_fill = C_GREEN_T if is_ref else C_CYAN
            sub_txt = f"n={n_tot} · ref {ref_pct_val:.1f}%" if (ref_pct_val is not None and not is_ref) else f"n={n_tot}"

            if is_ref:
                d_txt, d_col = "REF", C_GREEN_T
                p_txt, p_col = "REF", C_GREEN_T
            else:
                if delta_raw is not None:
                    dv = float(delta_raw)
                    d_txt = _fmt_signed_pp(dv, 2)
                    d_col = _delta_color(dv)
                else:
                    d_txt, d_col = "—", C_INK3
                if rows_all_holm:
                    raw_p = brow.get("holm_p") if brow.get("holm_p") is not None else brow.get("mcnemar_holm_p")
                else:
                    raw_p = brow.get("mcnemar_p") if brow.get("mcnemar_p") is not None else (
                        brow.get("holm_p") if brow.get("holm_p") is not None else brow.get("mcnemar_holm_p")
                    )
                if raw_p is not None:
                    pv = float(raw_p)
                    p_txt = _fmt_p_val(pv, compact=True)
                    p_col = C_GREEN_T if pv >= 0.05 else C_WARN
                else:
                    p_txt, p_col = "—", C_INK3

            ref_tick_svg = ""
            if ref_pct_val is not None and not is_ref:
                rx_tick = bar_x + max(0.0, min(100.0, ref_pct_val)) / 100.0 * bar_w
                ref_tick_svg = f'<line x1="{rx_tick:.1f}" y1="{ry - 10.5:.1f}" x2="{rx_tick:.1f}" y2="{ry + 6.5:.1f}" stroke="{C_GREEN_T}" stroke-width="2.0"/>'

            parts.append(
                f'<text x="438.0" y="{ry:.1f}" fill="{C_INK1}" font-family="{FONT_UI}" font-size="12.5" font-weight="600">{_esc(_no_ellipsis(bname, 16))}</text>'
                f'<text x="438.0" y="{ry + 13.0:.1f}" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.2">{_esc(sub_txt)}</text>'
                f'<rect x="{bar_x:.1f}" y="{ry - 8.0:.1f}" width="{bar_w:.1f}" height="12" rx="2" fill="rgba(255,255,255,0.06)"/>'
                f'<rect x="{bar_x:.1f}" y="{ry - 8.0:.1f}" width="{fill_w:.1f}" height="12" rx="2" fill="{bar_fill}" fill-opacity="0.72"/>'
                f'<line x1="{w_x0:.1f}" y1="{ry - 2.0:.1f}" x2="{w_x1:.1f}" y2="{ry - 2.0:.1f}" stroke="{C_INK1}" stroke-width="1.4"/>'
                f'<line x1="{w_x0:.1f}" y1="{ry - 5.5:.1f}" x2="{w_x0:.1f}" y2="{ry + 1.5:.1f}" stroke="{C_INK1}" stroke-width="1.2"/>'
                f'<line x1="{w_x1:.1f}" y1="{ry - 5.5:.1f}" x2="{w_x1:.1f}" y2="{ry + 1.5:.1f}" stroke="{C_INK1}" stroke-width="1.2"/>'
                + ref_tick_svg
                + f'<text x="875.0" y="{ry + 1.0:.1f}" text-anchor="end" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="12.0" font-weight="700">{pct:.2f}%</text>'
                f'<text x="950.0" y="{ry + 1.0:.1f}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.5">{passed}/{n_tot}</text>'
                f'<text x="1015.0" y="{ry + 1.0:.1f}" text-anchor="end" fill="{d_col}" font-family="{FONT_MONO}" font-size="11.0" font-weight="700">{_esc(d_txt)}</text>'
                f'<text x="1080.0" y="{ry + 1.0:.1f}" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.5">±{half_pp:.1f}</text>'
                f'<text x="1142.0" y="{ry + 1.0:.1f}" text-anchor="end" fill="{p_col}" font-family="{FONT_MONO}" font-size="11.0" font-weight="700">{_esc(p_txt)}</text>'
            )
    else:
        # KL-only audit detail table
        parts.append(
            f'<text x="438.0" y="139.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="12" font-weight="700" letter-spacing="1.5">STAGE 1 AUDIT METADATA (PAIRED LOGIT SCREENING)</text>'
            f'<text x="1142.0" y="139.0" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.0">Stage 2 benchmark suite pending</text>'
            f'<line x1="438.0" y1="152.0" x2="1142.0" y2="152.0" stroke="{C_LINE}" stroke-width="1"/>'
        )
        kl_method_raw = _no_ellipsis(_sandwich_label(str((kl or {}).get("method") or "Teacher-forced full-vocab FP64 KL")), 48)
        vocab_desc = (
            f"{int(kl['vocab_size']):,} tokens"
            if (kl and kl.get("vocab_size"))
            else ("Top-20 shared support" if "top" in kl_method_raw.lower() else "Full model vocabulary")
        )
        kl_rows: list[tuple[str, str]] = [
            ("Reference Distribution", ref_label),
            ("Evaluation Method", kl_method_raw),
            ("Logit Support" if "top" in kl_method_raw.lower() and not (kl and kl.get("vocab_size")) else "Vocabulary Size", vocab_desc),
            ("Tokens Evaluated", f"{int(kl['tokens_evaluated']):,} paired tokens" if (kl and kl.get("tokens_evaluated")) else "Paired calibration suite"),
            ("Layer Split / Mask", _no_ellipsis(f"{arm_disp} · {sub_tag}", 48)),
        ]
        for idx_k, (k_lbl, k_val_s) in enumerate(kl_rows):
            ky = 178.0 + idx_k * 31.0
            parts.append(
                f'<text x="438.0" y="{ky:.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{_esc(k_lbl)}</text>'
                f'<text x="1142.0" y="{ky:.1f}" text-anchor="end" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="11.2" font-weight="600">{_esc(_no_ellipsis(k_val_s, 54))}</text>'
                + (f'<line x1="438.0" y1="{ky + 10.0:.1f}" x2="1142.0" y2="{ky + 10.0:.1f}" stroke="{C_GRID}" stroke-width="1"/>' if idx_k < len(kl_rows) - 1 else "")
            )

    # ── Bottom Verdict Banner (x=40, y=348, w=1120, h=32) ──
    tm_flag = " · --no-thinking" if tm_raw == "off" else (" · --thinking" if tm_raw == "on" else "")
    ci_span = ""
    if ci_halves:
        lo_h, hi_h = min(ci_halves), max(ci_halves)
        ci_span = f" · 95% CI ±{lo_h:.1f}–{hi_h:.1f} pp" if abs(hi_h - lo_h) >= 0.05 else f" · 95% CI ±{lo_h:.1f} pp"
    p_banner_lbl = "Min Holm-McNemar p" if min_p_is_holm else "Min McNemar p"

    if is_ref:
        v_fg, v_bg, v_bd = C_GREEN_T, "rgba(118,167,19,0.12)", "rgba(180,240,78,0.48)"
        v_txt = f"✓ FULL-PRECISION REFERENCE ({ref_short}) · Paired KL & Stage 2 baseline{ci_span}{tm_flag}"
    elif benches and ((min_p is not None and min_p < 0.05) or s2_verdict == "degraded"):
        v_fg, v_bg, v_bd = C_WARN, "rgba(242,194,48,0.12)", "rgba(242,194,48,0.52)"
        if min_p is not None and min_p < 0.05:
            v_txt = f"● SIGNIFICANT DELTA vs {ref_short} · {p_banner_lbl} = {_fmt_p_val(min_p)}{ci_span}{tm_flag}"
        else:
            p_seg = f" · {p_banner_lbl} = {_fmt_p_val(min_p)}" if min_p is not None else ""
            v_txt = f"● DEGRADATION FLAGGED vs {ref_short}{p_seg}{ci_span}{tm_flag}"
    elif benches and s2_verdict == "non_inferior" and (min_p is None or min_p >= 0.05):
        v_fg, v_bg, v_bd = C_GREEN_T, "rgba(118,167,19,0.12)", "rgba(180,240,78,0.48)"
        p_seg = f" · {p_banner_lbl} = {_fmt_p_val(min_p)}" if min_p is not None else ""
        v_txt = f"✓ NON-INFERIOR vs {ref_short}{p_seg}{ci_span}{tm_flag}"
    elif benches and min_p is not None:
        v_fg, v_bg, v_bd = C_CYAN, "rgba(95,215,230,0.10)", "rgba(95,215,230,0.45)"
        v_txt = f"NO SIGNIFICANT DEGRADATION vs {ref_short} · {p_banner_lbl} = {_fmt_p_val(min_p)} (NI inconclusive){ci_span}{tm_flag}"
    elif benches:
        v_fg, v_bg, v_bd = C_CYAN, "rgba(95,215,230,0.10)", "rgba(95,215,230,0.45)"
        v_txt = f"PAIRED STAGE 2 ACCURACY RECORDED vs {ref_short}{ci_span}{tm_flag}"
    else:
        v_fg, v_bg, v_bd = C_CYAN, "rgba(95,215,230,0.10)", "rgba(95,215,230,0.45)"
        v_txt = f"STAGE 1 KL MEASURED vs {ref_short} · Mean KL {float((kl or {}).get('mean_kl') or 0.0):.4f} nats"
    v_fs = 11.0 if len(v_txt) <= 102 else (10.0 if len(v_txt) <= 118 else 9.2)

    parts.append(
        f'<rect x="40" y="348" width="1120" height="32" rx="4" fill="{v_bg}" stroke="{v_bd}" stroke-width="1"/>'
        f'<text x="600" y="368" text-anchor="middle" fill="{v_fg}" font-family="{FONT_MONO}" font-size="{v_fs:.1f}" font-weight="700">{_esc(v_txt)}</text>'
        f'<text x="40" y="396" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.0">HybridAFD · Companion Fidelity Card · {"Paired Stage 1 + Stage 2 Evaluation" if benches else "Stage 1 Logit-Fidelity Evaluation"}</text>'
        f'<text x="1160" y="396" text-anchor="end" fill="{C_CYAN}" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">{_esc(f"{REPO_URL}  ·  {HANDLE}")}</text>'
        "</svg>"
    )
    return "\n".join(parts) + "\n"


def render_model_fidelity_suite_svg(model_slug: str, arms: list[dict[str, Any]]) -> str:
    """Render a deterministic 1200x675 Model-Level Fidelity & Speed-Pareto Suite SVG (zero ellipsis)."""
    arm_records: list[dict[str, Any]] = []
    for raw_arm in arms:
        if not isinstance(raw_arm, dict):
            continue
        clean = schema_mod.sanitize_ips(raw_arm)
        fid = _extract_fidelity(clean)
        if fid is None:
            continue
        kl = fid.get("kl") if isinstance(fid.get("kl"), dict) else None
        st2 = fid.get("stage2") if isinstance(fid.get("stage2"), dict) else None
        benches = st2.get("benchmarks") if (st2 and isinstance(st2.get("benchmarks"), dict) and st2["benchmarks"]) else {}
        is_ref = _fidelity_is_reference(fid)
        model_disp, arm_disp, arm_short, sub_tag = _fidelity_arm_labels(clean, fid)
        speed_val, speed_tag, kv_tag = _fidelity_arm_speed_and_kv(clean)
        mean_kl = float(kl["mean_kl"]) if (kl and kl.get("mean_kl") is not None) else None
        top1 = None
        if kl:
            t1_raw = kl.get("top1_agreement_pct") if kl.get("top1_agreement_pct") is not None else kl.get("top1_pct")
            if t1_raw is not None:
                top1 = float(t1_raw)
        arm_min_p, arm_is_holm = _fidelity_min_p(st2) if st2 else (None, False)
        arm_records.append({
            "model_disp": model_disp,
            "arm_disp": arm_disp,
            "arm_short": arm_short,
            "sub_tag": sub_tag,
            "is_ref": is_ref,
            "mean_kl": mean_kl,
            "top1": top1,
            "delta_pct": float(kl["delta_pct"]) if (kl and kl.get("delta_pct") is not None) else None,
            "vocab_size": int(kl["vocab_size"]) if (kl and kl.get("vocab_size")) else None,
            "kl_method": str((kl or {}).get("method") or ""),
            "ref_label": _no_ellipsis(_sandwich_label(str((kl or {}).get("reference_label") or (st2 or {}).get("reference_label") or "")), 34),
            "speed_val": speed_val,
            "speed_tag": speed_tag,
            "kv_tag": kv_tag,
            "benches": benches,
            "min_p": arm_min_p,
            "min_p_is_holm": arm_is_holm,
            "verdict": str((st2 or {}).get("verdict") or "").strip().lower(),
            "thinking_mode": str((st2 or {}).get("thinking_mode") or "").strip().lower(),
            "date_str": _date_label(clean.get("timestamp_utc")),
            "quant": _no_ellipsis(_sandwich_label(str(((clean.get("topology") or {}).get("model") or {}).get("quant") or clean.get("quant_family") or "")), 24),
        })

    if not arm_records:
        raise ValueError(f"No evaluated fidelity arms provided for model '{model_slug}'")

    # Sort: reference first, then ascending mean_kl, then descending speed
    arm_records.sort(key=lambda r: (0 if r["is_ref"] else 1, r["mean_kl"] if r["mean_kl"] is not None else 999.0, -(r["speed_val"] or 0.0)))
    shown_arms = arm_records[:6]

    arm_palette = [C_CYAN, C_VIOLET_T, C_MAG_4, C_WARN, C_WIRE_T, C_VIOLET_2_T]
    p_idx = 0
    for rec in shown_arms:
        if rec["is_ref"]:
            rec["color"] = C_GREEN_T
        else:
            rec["color"] = arm_palette[p_idx % len(arm_palette)]
            p_idx += 1

    model_title = _no_ellipsis(
        next((r["model_disp"] for r in shown_arms if r["model_disp"] and r["model_disp"] != "Model"), _sandwich_label(model_slug)),
        34,
    )
    ref_arm = next((r for r in shown_arms if r["is_ref"]), None)
    ref_label = (
        (ref_arm["arm_disp"] if ref_arm else "")
        or next((r["ref_label"] for r in shown_arms if r["ref_label"]), "")
        or "100% BF16 Reference"
    )
    ref_label = _no_ellipsis(_sandwich_label(ref_label), 34)
    ref_short = "BF16" if "bf16" in ref_label.lower() else _no_ellipsis(ref_label, 14)

    date_str = max((r["date_str"] for r in arm_records if r["date_str"]), default="")
    tm_vals = [r["thinking_mode"] for r in arm_records if r["thinking_mode"] in ("off", "on")]
    tm_mode = tm_vals[0] if tm_vals else ""
    tm_pill = "THINKING: ON" if tm_mode == "on" else ("THINKING: OFF" if tm_mode == "off" else "")

    shown_has_s2 = any(bool(r["benches"]) for r in shown_arms)
    any_arm_has_s2 = any(bool(r["benches"]) for r in arm_records)
    vocab_val = next((r["vocab_size"] for r in arm_records if r["vocab_size"]), None)
    has_top_k_method = any("top" in r["kl_method"].lower() for r in arm_records)
    vocab_k = (
        f"{round(vocab_val / 1000.0)}K FP64"
        if (vocab_val and vocab_val >= 1000)
        else ("Top-20 FP64" if has_top_k_method else "Full-Vocab")
    )
    suite_pill = f"{vocab_k} KL + Stage 2 Standard" if any_arm_has_s2 else f"{vocab_k} KL Screening"

    quants_seen = [r["quant"] for r in shown_arms if r["quant"] and r["quant"].lower() != "unknown"]
    if any("nvfp4" in q.lower() for q in quants_seen):
        family_pill = "BF16 + NVFP4 Sandwiches"
    elif any("fp8" in q.lower() for q in quants_seen):
        family_pill = "BF16 + FP8-B128 Sandwiches"
    elif quants_seen:
        family_pill = _no_ellipsis(f"{quants_seen[0]} Fidelity Suite", 28)
    else:
        family_pill = "Mixed-Precision Sandwiches"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CARD_W}" height="{CARD_H}" viewBox="0 0 {CARD_W} {CARD_H}" role="img" aria-label="{_esc(model_title)} Model Fidelity Suite">',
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
        '<svg x="38" y="32" width="31" height="24" viewBox="0 0 36 28">',
        f'  <rect x="2.5" y="3.5" width="8.5" height="9" rx="1.2" fill="none" stroke="{C_GREEN_T}" stroke-width="2.0"/>',
        f'  <rect x="2.5" y="15.5" width="8.5" height="9" rx="1.2" fill="none" stroke="{C_CYAN}" stroke-width="2.0"/>',
        f'  <path d="M12.5 11 H17.5 M12.5 17 H17.5" stroke="{C_WIRE_T}" stroke-width="2.1" stroke-linecap="round"/>',
        f'  <rect x="19" y="3.5" width="14.5" height="21" rx="2.0" fill="none" stroke="{C_VIOLET_T}" stroke-width="2.0"/>',
        f'  <rect x="22.5" y="19.5" width="4.5" height="1.8" rx="0.9" fill="{C_VIOLET_T}"/>',
        f'  <circle cx="30" cy="20.4" r="1.1" fill="{C_VIOLET_T}"/>',
        "</svg>",
        f'<text x="78" y="49" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="16" font-weight="700" letter-spacing="0.6">HybridAFD  ·  Model Fidelity &amp; Accuracy Suite</text>',
    ]

    # Top-right header pills
    rx_cur = 1160.0
    if date_str:
        p_svg, pw = _pill_svg(rx_cur, 33.0, date_str, fg=C_INK3, border=C_LINE, bg=C_SCREEN, font_size=10.4, height=21.0, align_right=True)
        parts.append(p_svg)
        rx_cur -= pw + 6.0
    arms_pill = (
        f"TOP {len(shown_arms)} OF {len(arm_records)} ARMS"
        if len(arm_records) > len(shown_arms)
        else f"{len(arm_records)} MEASURED ARMS"
    )
    p_svg, pw = _pill_svg(rx_cur, 33.0, arms_pill, fg=C_GREEN_T, border="rgba(180,240,78,0.45)", bg="rgba(118,167,19,0.12)", font_size=10.4, height=21.0, align_right=True)
    parts.append(p_svg)
    rx_cur -= pw + 6.0
    if tm_pill:
        p_svg, pw = _pill_svg(rx_cur, 33.0, tm_pill, fg=C_CYAN, border="rgba(95,215,230,0.45)", bg="rgba(95,215,230,0.10)", font_size=10.4, height=21.0, align_right=True)
        parts.append(p_svg)

    # Row 2: Model title + pills + right-aligned reference
    m_fs = 31.0 if len(model_title) <= 22 else (27.0 if len(model_title) <= 28 else 24.0)
    parts.append(
        f'<text x="40" y="86" fill="{C_INK1}" font-family="{FONT_FIG}" font-size="{m_fs:.0f}" font-weight="700" letter-spacing="0.3">{_esc(model_title)}</text>'
    )
    px_cur = 40.0 + _approx_px(model_title, m_fs, 0.59) + 18.0
    p_svg, pw = _pill_svg(px_cur, 65.0, family_pill, fg=C_GREEN_T, border="rgba(180,240,78,0.45)", bg="rgba(118,167,19,0.14)", font_size=10.8, height=22.0)
    if px_cur + pw <= 840.0:
        parts.append(p_svg)
        px_cur += pw + 7.0
    p_svg, pw = _pill_svg(px_cur, 65.0, suite_pill, fg=C_CYAN, border="rgba(95,215,230,0.45)", bg="rgba(95,215,230,0.10)", font_size=10.8, height=22.0)
    if px_cur + pw <= 870.0:
        parts.append(p_svg)
    parts.append(
        f'<text x="1160" y="81" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.8">Reference: {_esc(ref_label)}</text>'
        f'<line x1="40" y1="99" x2="1160" y2="99" stroke="{C_LINE}" stroke-width="1"/>'
    )

    # ── Top-Left Panel: Stage 1 Mean KL Bars (x=40, y=111, w=552, h=214) ──
    parts.append(
        f'<rect x="40.0" y="111.0" width="552.0" height="214.0" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
        f'<rect x="40.0" y="111.0" width="552.0" height="2.5" rx="1" fill="{C_CYAN}"/>'
        f'<text x="56.0" y="133.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="11.5" font-weight="700" letter-spacing="1.4">STAGE 1 · MEAN KL vs {_esc(ref_short.upper())} (LOWER IS CLOSER TO {_esc(ref_short.upper())})</text>'
        f'<text x="576.0" y="133.0" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.5">KL (nats) · Top-1</text>'
    )
    kl_arms = [r for r in shown_arms if r["mean_kl"] is not None]
    kl_max_bar = max([float(r["mean_kl"]) for r in kl_arms] + [0.005]) * 1.22
    n_kl = len(kl_arms)
    kl_pitch = 33.5 if n_kl <= 5 else 28.0
    kl_y0 = 164.0 if n_kl <= 5 else 158.0
    for idx_k, rec in enumerate(kl_arms):
        ky = kl_y0 + idx_k * kl_pitch
        mkv = float(rec["mean_kl"])
        bw = 4.0 if mkv <= 0.0 else max(4.0, min(182.0, (mkv / kl_max_bar) * 182.0))
        lbl_col = C_INK1 if idx_k < 2 else C_INK2
        t1_str = f"{rec['top1']:.2f}%" if rec["top1"] is not None else ("100.00%" if rec["is_ref"] else "—")
        parts.append(
            f'<text x="56.0" y="{ky:.1f}" fill="{lbl_col}" font-family="{FONT_UI}" font-size="11.2" font-weight="600">{_esc(_no_ellipsis(rec["arm_disp"], 28))}</text>'
            f'<text x="56.0" y="{ky + 11.5:.1f}" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="8.6">{_esc(_no_ellipsis(rec["sub_tag"], 30))}</text>'
            f'<rect x="260.0" y="{ky - 8.0:.1f}" width="182.0" height="12" rx="2" fill="rgba(255,255,255,0.055)"/>'
            f'<rect x="260.0" y="{ky - 8.0:.1f}" width="{bw:.1f}" height="12" rx="2" fill="{rec["color"]}" fill-opacity="0.88"/>'
            f'<text x="504.0" y="{ky + 2.0:.1f}" text-anchor="end" fill="{rec["color"]}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700">{mkv:.4f}</text>'
            f'<text x="576.0" y="{ky + 2.0:.1f}" text-anchor="end" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="10.2">{_esc(t1_str)}</text>'
        )

    # ── Top-Right Panel: Speed vs Fidelity 2D Pareto Scatter (x=608, y=111, w=552, h=214) ──
    scatter_pts = [r for r in shown_arms if r["mean_kl"] is not None and r["speed_val"] is not None]
    speed_axis_lbl = f"{scatter_pts[0]['speed_tag']} tok/s" if scatter_pts and len({r["speed_tag"] for r in scatter_pts}) == 1 else "Peak tok/s"
    parts.append(
        f'<rect x="608.0" y="111.0" width="552.0" height="214.0" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
        f'<rect x="608.0" y="111.0" width="552.0" height="2.5" rx="1" fill="{C_MAG_4}"/>'
        f'<text x="624.0" y="133.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="11.5" font-weight="700" letter-spacing="1.4">SPEED vs FIDELITY PARETO ({_esc(speed_axis_lbl.upper())} · KV CAPACITY)</text>'
        f'<text x="1144.0" y="133.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.2">← closer to {_esc(ref_short)}</text>'
    )
    if len(scatter_pts) >= 2:
        px0, px1 = 666.0, 1136.0
        py_top, py_bot = 153.0, 293.0
        kls = [float(r["mean_kl"]) for r in scatter_pts]
        spds = [float(r["speed_val"]) for r in scatter_pts]
        x_max = _nice_axis_max(max(kls) * 1.16 if max(kls) > 0 else 0.024, steps=3)
        y_hi = _nice_axis_max(max(spds) * 1.12, steps=4)
        y_lo_raw = min(spds) * 0.72
        y_lo = max(0.0, math.floor(y_lo_raw / (y_hi / 8.0)) * (y_hi / 8.0)) if y_hi > 0 else 0.0
        if y_hi - y_lo < 10.0:
            y_lo = 0.0
            y_hi = max(10.0, y_hi)

        def SX(kl_v: float) -> float:
            return px0 + (max(0.0, kl_v) / max(1e-9, x_max)) * (px1 - px0)

        def SY(sp_v: float) -> float:
            return py_bot - ((sp_v - y_lo) / max(1e-9, y_hi - y_lo)) * (py_bot - py_top)

        # Gridlines (Y: 4 steps, X: 4 steps)
        for j in range(4):
            yv = y_lo + (y_hi - y_lo) * (j / 3.0)
            gy = SY(yv)
            parts.append(
                f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{C_GRID}"/>'
                f'<text x="{px0 - 7.0:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.0">{_esc(_fmt(yv, 0))}</text>'
            )
        for j in range(4):
            xv = x_max * (j / 3.0)
            gx = SX(xv)
            parts.append(
                f'<line x1="{gx:.1f}" y1="{py_top:.1f}" x2="{gx:.1f}" y2="{py_bot:.1f}" stroke="{C_GRID}"/>'
                f'<text x="{gx:.1f}" y="307.0" text-anchor="middle" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.0">{xv:.3f}</text>'
            )
        parts.append(
            f'<text x="{(px0 + px1) / 2:.1f}" y="319.0" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.8">Mean KL Divergence vs {_esc(ref_short)} (nats, {_esc(vocab_k)})</text>'
            f'<text x="625.0" y="{(py_top + py_bot) / 2:.1f}" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.8" transform="rotate(-90 625.0 {(py_top + py_bot) / 2:.1f})">{_esc(speed_axis_lbl)}</text>'
        )

        # True 2D Pareto frontier (minimize mean_kl, maximize speed_val)
        by_kl = sorted(scatter_pts, key=lambda r: (float(r["mean_kl"]), -float(r["speed_val"])))
        frontier: list[dict[str, Any]] = []
        best_spd = -1.0
        for rec in by_kl:
            sv = float(rec["speed_val"])
            if sv > best_spd + 1e-6:
                frontier.append(rec)
                best_spd = sv
        if len(frontier) >= 2:
            f_pts = " ".join(f"{SX(float(r['mean_kl'])):.1f},{SY(float(r['speed_val'])):.1f}" for r in frontier)
            parts.append(
                f'<polyline points="{f_pts}" fill="none" stroke="{C_CYAN}" stroke-opacity="0.55" stroke-width="1.8" stroke-dasharray="4 3"/>'
            )

        # Full 2D bounding-box collision-safe label placement (checks both anchors & point circles)
        placed_rects: list[tuple[float, float, float, float]] = []
        pt_coords = [(SX(float(r["mean_kl"])), SY(float(r["speed_val"]))) for r in scatter_pts]
        for idx_pt, rec in enumerate(scatter_pts):
            cx, cy = pt_coords[idx_pt]
            kv_sfx = f" ({rec['kv_tag']})" if rec["kv_tag"] else ""
            cand_top = f"{rec['arm_short']}{kv_sfx}"
            lbl_top = cand_top if len(cand_top) <= 26 else rec["arm_short"]
            lbl_bot = f"{float(rec['speed_val']):.1f} tok/s · KL {float(rec['mean_kl']):.4f}"
            est_w = max(_approx_px(lbl_top, 9.5, 0.62), _approx_px(lbl_bot, 8.6, 0.62)) + 6.0

            pref_anchor = "start" if cx < (px0 + (px1 - px0) * 0.45) else "end"
            alt_anchor = "end" if pref_anchor == "start" else "start"
            best_choice: tuple[int, float, str, float, float, tuple[float, float, float, float]] | None = None
            for anc in (pref_anchor, alt_anchor):
                tx_c = cx + 9.0 if anc == "start" else cx - 9.0
                x0_c = tx_c if anc == "start" else tx_c - est_w
                x1_c = tx_c + est_w if anc == "start" else tx_c
                if x0_c < px0 + 2.0 or x1_c > px1 - 2.0:
                    continue
                for dy in (-7.0, 13.0, -25.0, 29.0, -42.0, 45.0, -58.0, 61.0):
                    ty_c = max(py_top + 10.0, min(py_bot - 14.0, cy + dy))
                    y0_c, y1_c = ty_c - 10.0, ty_c + 14.0
                    overlaps = 0
                    for rx0, rx1, ry0, ry1 in placed_rects:
                        if x0_c < rx1 + 4.0 and x1_c + 4.0 > rx0 and y0_c < ry1 + 2.0 and y1_c + 2.0 > ry0:
                            overlaps += 1
                    for j_pt, (ox, oy) in enumerate(pt_coords):
                        if j_pt == idx_pt:
                            continue
                        if x0_c - 6.0 <= ox <= x1_c + 6.0 and y0_c - 6.0 <= oy <= y1_c + 6.0:
                            overlaps += 1
                    score = (overlaps, abs(dy) + (8.0 if anc != pref_anchor else 0.0), anc, tx_c, ty_c, (x0_c, x1_c, y0_c, y1_c))
                    if best_choice is None or (score[0], score[1]) < (best_choice[0], best_choice[1]):
                        best_choice = score
                    if overlaps == 0 and anc == pref_anchor and abs(dy) <= 13.0:
                        break
            if best_choice is not None:
                _, _, anchor, tx, ty, rect = best_choice
            else:
                anchor = pref_anchor
                tx = cx + 9.0 if anchor == "start" else cx - 9.0
                ty = max(py_top + 10.0, min(py_bot - 14.0, cy - 7.0))
                rect = (tx if anchor == "start" else tx - est_w, tx + est_w if anchor == "start" else tx, ty - 10.0, ty + 14.0)
            placed_rects.append(rect)
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{rec["color"]}" stroke="{C_SCREEN}" stroke-width="1.6"/>'
                f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" fill="{rec["color"]}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">{_esc(lbl_top)}</text>'
                f'<text x="{tx:.1f}" y="{ty + 11.0:.1f}" text-anchor="{anchor}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="8.6">{_esc(lbl_bot)}</text>'
            )
    else:
        parts.append(
            f'<text x="884.0" y="218.0" text-anchor="middle" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="11.5" font-weight="600">Throughput metrics needed on ≥ 2 arms for Pareto scatter</text>'
            f'<text x="884.0" y="238.0" text-anchor="middle" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.8">Stage 1 KL rankings shown at left</text>'
        )

    # ── Bottom Panel: Stage 2 Accuracy Matrix OR Stage 1 Summary Table (x=40, y=337, w=1120, h=260) ──
    parts.append(
        f'<rect x="40" y="337.0" width="1120" height="260.0" rx="4" fill="{C_SCREEN}" stroke="{C_LINE}" stroke-width="1"/>'
        f'<rect x="40" y="337.0" width="1120" height="2.5" rx="1" fill="{C_GREEN_T if shown_has_s2 else C_CYAN}"/>'
    )

    # Compute verdict stats across ALL arm_records (never omit hidden arms or count untested arms!)
    non_ref_arms = [r for r in arm_records if not r["is_ref"]]
    tested_arms = [r for r in non_ref_arms if r["min_p"] is not None]
    all_min_ps: list[float] = [float(r["min_p"]) for r in tested_arms]
    all_p_is_holm = bool(tested_arms) and all(r["min_p_is_holm"] for r in tested_arms)
    any_degraded = any(r["verdict"] == "degraded" for r in non_ref_arms)
    all_ci_halves: list[float] = []
    for r in arm_records:
        for brow in r["benches"].values():
            if isinstance(brow, dict) and int(brow.get("n") or 0) > 0:
                _, _, h_pp = _wilson_ci95_pct(int(brow.get("passed") or 0), int(brow.get("n") or 0))
                if h_pp > 0.0:
                    all_ci_halves.append(h_pp)
    suite_p_col_hdr = "MIN HOLM p" if all_p_is_holm else "MIN McNEMAR p"
    suite_p_method = "Holm-corrected paired McNemar p" if all_p_is_holm else "Paired McNemar p"
    if shown_has_s2:
        canonical_order = ["ifeval", "gsm8k", "humaneval_plus", "mbpp_plus"]
        seen_keys: list[str] = []
        for ck in canonical_order:
            if any(ck in r["benches"] for r in shown_arms):
                seen_keys.append(ck)
        for r in shown_arms:
            for k in r["benches"]:
                if k not in seen_keys:
                    seen_keys.append(k)
        bench_cols = seen_keys[:4]
        col_xs = [338.0, 526.0, 714.0, 902.0]
        bar_w_m = 128.0

        parts.append(
            f'<text x="56" y="359.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="11.5" font-weight="700" letter-spacing="1.4">STAGE 2 ACCURACY MATRIX  ·  PAIRED Δ vs {_esc(ref_short.upper())} REFERENCE</text>'
            f'<text x="1144" y="359.0" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.6">Centered Δ bar (±5 pp scale) · {_esc(suite_p_method)}</text>'
            f'<text x="56.0" y="382.0" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">CONFIGURATION &amp; MASK</text>'
        )
        for ci, bkey in enumerate(bench_cols):
            cx_col = col_xs[ci]
            n_sample = next((int(r["benches"][bkey].get("n") or 0) for r in shown_arms if bkey in r["benches"] and isinstance(r["benches"][bkey], dict)), 0)
            n_span = f' <tspan fill="{C_INK4}" font-weight="400">(n={n_sample})</tspan>' if n_sample > 0 else ""
            parts.append(
                f'<text x="{cx_col:.1f}" y="382.0" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="9.8" font-weight="700">{_esc(_bench_display_name(bkey))}{n_span}</text>'
            )
        parts.append(
            f'<text x="1144.0" y="382.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">{_esc(suite_p_col_hdr)}</text>'
            f'<line x1="56" y1="390.0" x2="1144" y2="390.0" stroke="{C_LINE}" stroke-width="1"/>'
        )

        # Reference scores lookup for computing deltas if missing
        ref_scores: dict[str, float] = {}
        if ref_arm:
            for bkey, brow in ref_arm["benches"].items():
                if isinstance(brow, dict) and brow.get("pct") is not None:
                    ref_scores[bkey] = float(brow["pct"])

        n_m_rows = len(shown_arms)
        m_pitch = 38.0 if n_m_rows <= 5 else 32.0
        m_y0 = 410.0 if n_m_rows <= 5 else 407.0
        for idx_r, rec in enumerate(shown_arms):
            ry = m_y0 + idx_r * m_pitch
            if idx_r % 2 == 1:
                parts.append(f'<rect x="48" y="{ry - 16.0:.1f}" width="1104" height="{m_pitch - 4.0:.1f}" rx="3" fill="rgba(255,255,255,0.02)"/>')
            parts.append(
                f'<circle cx="60.0" cy="{ry - 3.0:.1f}" r="3.5" fill="{rec["color"]}"/>'
                f'<text x="71.0" y="{ry:.1f}" fill="{C_INK1 if idx_r < 2 else C_INK2}" font-family="{FONT_UI}" font-size="11.5" font-weight="600">{_esc(_no_ellipsis(rec["arm_disp"], 28))}</text>'
                f'<text x="71.0" y="{ry + 12.0:.1f}" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="8.7">{_esc(_no_ellipsis(rec["sub_tag"], 26))}</text>'
            )
            for ci, bkey in enumerate(bench_cols):
                cx_col = col_xs[ci]
                brow = rec["benches"].get(bkey)
                if not isinstance(brow, dict) or brow.get("pct") is None:
                    parts.append(
                        f'<text x="{cx_col:.1f}" y="{ry:.1f}" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="11.2">—</text>'
                    )
                    continue
                pct = float(brow["pct"])
                passed = int(brow.get("passed") or 0)
                n_tot = int(brow.get("n") or 0)
                if n_tot > 0:
                    _, _, h_pp = _wilson_ci95_pct(passed, n_tot)
                    if h_pp > 0.0:
                        all_ci_halves.append(h_pp)
                center_x = cx_col + bar_w_m / 2.0
                parts.append(
                    f'<text x="{cx_col:.1f}" y="{ry:.1f}" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="11.8" font-weight="700">{pct:.2f}%</text>'
                )
                if rec["is_ref"]:
                    parts.append(
                        f'<text x="{cx_col + bar_w_m:.1f}" y="{ry:.1f}" text-anchor="end" fill="{C_GREEN_T}" font-family="{FONT_MONO}" font-size="10.0" font-weight="600">REF</text>'
                        f'<rect x="{cx_col:.1f}" y="{ry + 6.5:.1f}" width="{bar_w_m:.1f}" height="5.5" rx="2" fill="rgba(255,255,255,0.055)"/>'
                        f'<line x1="{center_x:.1f}" y1="{ry + 5.0:.1f}" x2="{center_x:.1f}" y2="{ry + 13.5:.1f}" stroke="{C_LINE2}" stroke-width="1"/>'
                    )
                else:
                    delta_raw = brow.get("delta_vs_ref_pp")
                    if delta_raw is None and bkey in ref_scores:
                        delta_raw = pct - ref_scores[bkey]
                    if delta_raw is not None:
                        dv = float(delta_raw)
                        d_txt = _fmt_signed_pp(dv, 2)
                        d_col = C_GREEN_T if dv >= 0.0 else C_INK2
                        bar_c = C_GREEN_T if dv >= 0.0 else (C_WARN if dv <= -2.5 else C_CYAN)
                        clamped = max(-5.0, min(5.0, dv))
                        seg_w = abs(clamped) / 5.0 * (bar_w_m / 2.0)
                        parts.append(
                            f'<text x="{cx_col + bar_w_m:.1f}" y="{ry:.1f}" text-anchor="end" fill="{d_col}" font-family="{FONT_MONO}" font-size="10.0" font-weight="600">{_esc(d_txt)}</text>'
                            f'<rect x="{cx_col:.1f}" y="{ry + 6.5:.1f}" width="{bar_w_m:.1f}" height="5.5" rx="2" fill="rgba(255,255,255,0.055)"/>'
                            f'<line x1="{center_x:.1f}" y1="{ry + 5.0:.1f}" x2="{center_x:.1f}" y2="{ry + 13.5:.1f}" stroke="{C_LINE2}" stroke-width="1"/>'
                        )
                        if seg_w >= 0.8:
                            bx_seg = center_x if clamped >= 0.0 else (center_x - seg_w)
                            parts.append(
                                f'<rect x="{bx_seg:.1f}" y="{ry + 6.5:.1f}" width="{seg_w:.1f}" height="5.5" rx="1.5" fill="{bar_c}" fill-opacity="0.85"/>'
                            )
                    else:
                        parts.append(
                            f'<text x="{cx_col + bar_w_m:.1f}" y="{ry:.1f}" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="10.0">—</text>'
                        )

            if rec["is_ref"]:
                hp_txt, hp_col = "BASELINE", C_GREEN_T
            elif rec["min_p"] is not None:
                mp = float(rec["min_p"])
                hp_txt = _fmt_p_val(mp)
                hp_col = C_GREEN_T if (mp >= 0.05 and rec["verdict"] == "non_inferior") else (C_CYAN if (mp >= 0.05 and rec["verdict"] != "degraded") else C_WARN)
            else:
                hp_txt, hp_col = "—", C_INK4
            parts.append(
                f'<text x="1144.0" y="{ry + 2.0:.1f}" text-anchor="end" fill="{hp_col}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700">{_esc(hp_txt)}</text>'
            )
    else:
        # KL-only multi-arm comparison table
        parts.append(
            f'<text x="56" y="359.0" fill="{C_INK3}" font-family="{FONT_LAB}" font-size="11.5" font-weight="700" letter-spacing="1.4">STAGE 1 MULTI-ARM COMPARISON TABLE (STAGE 2 SUITE PENDING)</text>'
            f'<text x="1144" y="359.0" text-anchor="end" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="9.6">Paired full-vocab KL divergence vs {_esc(ref_short)}</text>'
            f'<text x="56.0" y="382.0" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">CONFIGURATION</text>'
            f'<text x="410.0" y="382.0" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">SPLIT / MASK</text>'
            f'<text x="640.0" y="382.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">MEAN KL</text>'
            f'<text x="780.0" y="382.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">TOP-1</text>'
            f'<text x="950.0" y="382.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">THROUGHPUT</text>'
            f'<text x="1144.0" y="382.0" text-anchor="end" fill="{C_INK4}" font-family="{FONT_MONO}" font-size="9.5" font-weight="700">KV CAPACITY</text>'
            f'<line x1="56" y1="390.0" x2="1144" y2="390.0" stroke="{C_LINE}" stroke-width="1"/>'
        )
        m_pitch = 35.0 if len(shown_arms) <= 5 else 30.0
        for idx_r, rec in enumerate(shown_arms):
            ry = 414.0 + idx_r * m_pitch
            if idx_r % 2 == 1:
                parts.append(f'<rect x="48" y="{ry - 16.0:.1f}" width="1104" height="{m_pitch - 4.0:.1f}" rx="3" fill="rgba(255,255,255,0.02)"/>')
            kl_s = f"{rec['mean_kl']:.4f} nats" if rec["mean_kl"] is not None else "—"
            t1_s = f"{rec['top1']:.2f}%" if rec["top1"] is not None else ("100.00%" if rec["is_ref"] else "—")
            sp_s = f"{rec['speed_val']:.1f} tok/s ({rec['speed_tag']})" if rec["speed_val"] is not None else "—"
            kv_s = rec["kv_tag"] or "—"
            parts.append(
                f'<circle cx="60.0" cy="{ry - 3.5:.1f}" r="3.5" fill="{rec["color"]}"/>'
                f'<text x="71.0" y="{ry:.1f}" fill="{C_INK1 if idx_r < 2 else C_INK2}" font-family="{FONT_UI}" font-size="11.5" font-weight="600">{_esc(_no_ellipsis(rec["arm_disp"], 32))}</text>'
                f'<text x="410.0" y="{ry:.1f}" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.2">{_esc(_no_ellipsis(rec["sub_tag"], 24))}</text>'
                f'<text x="640.0" y="{ry:.1f}" text-anchor="end" fill="{rec["color"]}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700">{_esc(kl_s)}</text>'
                f'<text x="780.0" y="{ry:.1f}" text-anchor="end" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="11.0">{_esc(t1_s)}</text>'
                f'<text x="950.0" y="{ry:.1f}" text-anchor="end" fill="{C_INK1}" font-family="{FONT_MONO}" font-size="11.0" font-weight="600">{_esc(sp_s)}</text>'
                f'<text x="1144.0" y="{ry:.1f}" text-anchor="end" fill="{C_INK2}" font-family="{FONT_MONO}" font-size="10.8">{_esc(kv_s)}</text>'
            )

    # ── Bottom Verdict Banner (x=40, y=606, w=1120, h=26) ──
    tm_flag = " · --no-thinking" if tm_mode == "off" else (" · --thinking" if tm_mode == "on" else "")
    ci_note = ""
    if all_ci_halves:
        ci_note = f" · 95% CI ±{min(all_ci_halves):.1f}–{max(all_ci_halves):.1f} pp"
    suite_p_name = "HOLM-MCNEMAR" if all_p_is_holm else "MCNEMAR"
    n_tested = len(tested_arms)
    n_non_ref = len(non_ref_arms)
    tested_scope = f"ALL {n_tested} TESTED ARMS" if (n_tested > 0 and n_tested == n_non_ref) else f"{n_tested} OF {n_non_ref} TESTED ARMS"
    if any_arm_has_s2 and (all_min_ps or any_degraded):
        overall_p = min(all_min_ps) if all_min_ps else None
        if (overall_p is not None and overall_p < 0.05) or any_degraded:
            b_fg, b_bg, b_bd = C_WARN, "rgba(242,194,48,0.12)", "rgba(242,194,48,0.52)"
            if overall_p is not None and overall_p < 0.05:
                b_txt = f"● SIGNIFICANT DELTA DETECTED ({tested_scope} · MIN {suite_p_name} p = {_fmt_p_val(overall_p)}){ci_note}{tm_flag}"
            else:
                p_bit = f" · MIN {suite_p_name} p = {_fmt_p_val(overall_p)}" if overall_p is not None else ""
                b_txt = f"● DEGRADATION FLAGGED ({tested_scope}{p_bit}){ci_note}{tm_flag}"
        else:
            b_fg, b_bg, b_bd = C_CYAN, "rgba(95,215,230,0.10)", "rgba(95,215,230,0.45)"
            b_txt = f"NO SIGNIFICANT DEGRADATION ACROSS {tested_scope} ({suite_p_name} p ≥ {_fmt_p_val(overall_p)}){ci_note}{tm_flag}"
    elif any_arm_has_s2:
        b_fg, b_bg, b_bd = C_CYAN, "rgba(95,215,230,0.10)", "rgba(95,215,230,0.45)"
        b_txt = f"PAIRED STAGE 1 + STAGE 2 SUITE ACROSS {len(arm_records)} ARMS vs {ref_short}{ci_note}{tm_flag}"
    else:
        b_fg, b_bg, b_bd = C_CYAN, "rgba(95,215,230,0.10)", "rgba(95,215,230,0.45)"
        b_txt = f"STAGE 1 KL SUITE ACROSS {len(arm_records)} ARMS vs {ref_short} ({vocab_k})"
    b_fs = 10.6 if len(b_txt) <= 106 else (9.6 if len(b_txt) <= 122 else 8.8)

    parts.append(
        f'<rect x="40" y="606" width="1120" height="26" rx="4" fill="{b_bg}" stroke="{b_bd}" stroke-width="1"/>'
        f'<text x="600" y="623" text-anchor="middle" fill="{b_fg}" font-family="{FONT_MONO}" font-size="{b_fs:.1f}" font-weight="700">{_esc(b_txt)}</text>'
        f'<text x="40" y="649" fill="{C_INK3}" font-family="{FONT_MONO}" font-size="10.2">HybridAFD · Model-Level Fidelity &amp; Speed-Pareto Suite · Paired Multi-Arm Evaluation</text>'
        f'<text x="1160" y="649" text-anchor="end" fill="{C_CYAN}" font-family="{FONT_MONO}" font-size="10.8" font-weight="600">{_esc(f"{REPO_URL}  ·  {HANDLE}")}</text>'
        "</svg>"
    )
    return "\n".join(parts) + "\n"


def normalize_standalone_baseline_for_card(
    doc: dict[str, Any],
    catalog_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a hybridafd.standalone_baseline.v1 receipt into a v2-shaped run dict for card_svg."""
    rig = doc.get("rig") if isinstance(doc.get("rig"), dict) else {}
    mode = str(rig.get("mode") or "standalone_gpu")
    is_gpu = mode == "standalone_gpu"
    raw_nodes = rig.get("nodes") if isinstance(rig.get("nodes"), list) else []
    node = raw_nodes[0] if raw_nodes and isinstance(raw_nodes[0], dict) else {}
    eng = doc.get("engine") if isinstance(doc.get("engine"), dict) else {}
    mdl = doc.get("model") if isinstance(doc.get("model"), dict) else {}
    cm = catalog_model if isinstance(catalog_model, dict) else {}
    arch = cm.get("architecture") if isinstance(cm.get("architecture"), dict) else {}

    slug = str(mdl.get("slug") or cm.get("slug") or "")
    n_layers = int(mdl.get("layers") or cm.get("layers") or arch.get("total_layers") or 40)
    num_experts = mdl.get("experts") or arch.get("num_experts") or cm.get("experts") or cm.get("num_experts")
    topk = mdl.get("topk") or arch.get("num_experts_per_tok") or cm.get("topk") or cm.get("experts_per_token")

    chip = str(node.get("chip") or rig.get("label") or ("RTX GPU" if is_gpu else "Apple Silicon"))
    short_chip = chip.split("(")[0].strip()
    short_chip = re.sub(r"^(?:Standalone\s+)?(?:NVIDIA\s+|Apple\s+)", "", short_chip, flags=re.IGNORECASE).strip()
    short_chip = short_chip.replace("Blackwell Max-Q Workstation Edition", "").strip()
    short_chip = re.sub(r"\s+", " ", short_chip)

    mem_tot = float(
        node.get("vram_gib") if is_gpu else (node.get("ram_gib") or node.get("ram_gb") or node.get("cap_gib") or 0.0)
    )
    mem_lim = float(
        node.get("vram_gib") if is_gpu else (node.get("cap_gib") or node.get("ram_gib") or node.get("ram_gb") or 0.0)
    )
    cap_tag = f"{int(round(mem_tot))} GiB" if is_gpu and mem_tot > 0 else (f"{int(round(mem_tot))} GB" if mem_tot > 0 else "")
    node_label = f"{short_chip} ({cap_tag})" if cap_tag else short_chip

    node_id = "rtx0" if is_gpu else "mac0"
    kind = "cuda" if is_gpu else "metal"

    src_metrics = doc.get("metrics") if isinstance(doc.get("metrics"), dict) else {}
    src_mem = src_metrics.get("memory") if isinstance(src_metrics.get("memory"), dict) else {}
    peak_gib = float(
        (src_mem.get("gpu_vram_peak_gib") if is_gpu else (src_mem.get("mac_phys_footprint_peak_gb") or src_mem.get("mac_wired_peak_gib")))
        or 0.0
    )
    raw_mem_nodes = src_mem.get("nodes") if isinstance(src_mem.get("nodes"), list) else []
    norm_mem_nodes: list[dict[str, Any]] = []
    for mn in raw_mem_nodes:
        if not isinstance(mn, dict):
            continue
        mn_copy = dict(mn)
        mn_copy.setdefault("node_id", node_id)
        mn_copy.setdefault("kind", kind)
        mn_copy.setdefault("label", short_chip)
        pv = mn_copy.get("peak_gib") or mn_copy.get("phys_peak_gib") or peak_gib
        if pv:
            mn_copy["used_gib"] = float(pv)
            mn_copy["peak_gib"] = float(pv)
        if mn_copy.get("limit_gib") is None and mem_lim > 0:
            mn_copy["limit_gib"] = mem_lim
        if mn_copy.get("total_gib") is None and mem_tot > 0:
            mn_copy["total_gib"] = mem_tot
        norm_mem_nodes.append(mn_copy)
    if not norm_mem_nodes and peak_gib > 0:
        norm_mem_nodes.append({
            "node_id": node_id,
            "kind": kind,
            "label": short_chip,
            "used_gib": peak_gib,
            "peak_gib": peak_gib,
            "limit_gib": mem_lim,
            "total_gib": mem_tot,
        })

    norm_mem = dict(src_mem)
    norm_mem["nodes"] = norm_mem_nodes

    lc_rows: list[dict[str, Any]] = []
    ctx_map = src_metrics.get("context") if isinstance(src_metrics.get("context"), dict) else {}
    for ctx_key, ctx_val in ctx_map.items():
        if isinstance(ctx_val, dict) and ctx_val.get("prompt_tokens"):
            lc_rows.append({
                "label": str(ctx_key),
                "prompt_tokens": ctx_val.get("prompt_tokens"),
                "cold_ttft_s": ctx_val.get("cold_ttft_s"),
                "warm_ttft_s": ctx_val.get("warm_ttft_s"),
                "cold_prefill_tok_s": ctx_val.get("cold_prefill_tok_s"),
                "cold_decode_tok_s": ctx_val.get("cold_decode_tok_s"),
                "warm_decode_tok_s": ctx_val.get("warm_decode_tok_s"),
                "cold_warm_exact": ctx_val.get("cold_warm_exact"),
            })

    norm_metrics = dict(src_metrics)
    norm_metrics["memory"] = norm_mem
    if lc_rows:
        norm_metrics["long_context"] = lc_rows

    q = str(mdl.get("quant_family") or doc.get("quant_family") or cm.get("quant_family") or "").upper()
    rq = str(mdl.get("remote_quant_family") or "").upper()
    k_loc = mdl.get("local_layers")
    if rq and k_loc is not None:
        weights_str = f"{q}+{rq} K={int(k_loc)}"
    else:
        weights_str = str(cm.get("quant") or q)

    raw_model_name = str(cm.get("name") or mdl.get("name") or slug).split("(")[0].strip()

    # Derive truthful drafter identity from baseline run_config / afd_stats / parity / catalog
    rc = src_metrics.get("run_config") if isinstance(src_metrics.get("run_config"), dict) else {}
    af = src_metrics.get("afd_stats") if isinstance(src_metrics.get("afd_stats"), dict) else {}
    c1_src = src_metrics.get("c1") if isinstance(src_metrics.get("c1"), dict) else {}
    ds = c1_src.get("draft_stats") if isinstance(c1_src.get("draft_stats"), dict) else {}
    par = src_metrics.get("parity") if isinstance(src_metrics.get("parity"), dict) else {}
    drafts_disabled = bool(rc.get("drafts_disabled"))
    proposed = int(ds.get("draft_tokens_proposed") or 0)
    afd_mode = str(af.get("drafter_mode") or af.get("active_drafter") or rc.get("drafter_mode") or "").strip().lower()
    cat_drafter = cm.get("drafter") if isinstance(cm.get("drafter"), dict) else None
    drafter_enabled = False
    drafter_name: str | None = None
    if not drafts_disabled and (proposed > 0 or afd_mode not in ("", "none", "off")):
        if afd_mode == "mtp1":
            drafter_enabled, drafter_name = True, "MTP-1"
        elif "dflash" in afd_mode:
            drafter_enabled, drafter_name = True, "Adaptive DFlash2"
        elif "copy_drafter_on_vs_off_exact" in par and not (cat_drafter and cat_drafter.get("bundled")):
            drafter_enabled, drafter_name = True, "Copy-Drafter"
        elif cat_drafter and cat_drafter.get("bundled") and cat_drafter.get("name"):
            drafter_enabled, drafter_name = True, str(cat_drafter["name"])
        elif "mtp_on_vs_off_exact" in par or "mtp" in afd_mode:
            drafter_enabled, drafter_name = True, "Native MTP"
        elif eng.get("speculative_decoding"):
            drafter_enabled, drafter_name = True, str(eng["speculative_decoding"])
        else:
            drafter_enabled, drafter_name = True, "Speculative"

    return {
        "id": str(doc.get("id") or slug),
        "schema": str(doc.get("schema") or "hybridafd.standalone_baseline.v1"),
        "timestamp_utc": doc.get("timestamp_utc"),
        "title": doc.get("title") or f"{raw_model_name} · Standalone {node_label}",
        "config": {
            "model_slug": slug,
            "execution_topology": mode,
            "context_len": eng.get("context_len") or eng.get("max_context"),
            "parallel_slots": eng.get("parallel_slots") or eng.get("max_slots"),
            "local_layers": k_loc,
            "local_layer_mask": mdl.get("local_layer_mask") or eng.get("local_layer_mask"),
            "quant": q.lower(),
            "remote_quant": rq.lower() if rq else None,
            "drafter_enabled": drafter_enabled,
            "drafter_name": drafter_name,
        },
        "topology": {
            "title": f"Standalone {node_label}" + (f" ({weights_str})" if rq else ""),
            "model": {
                "id": mdl.get("hf_repo") or cm.get("upstream_repo") or slug,
                "name": raw_model_name,
                "quant": weights_str,
                "params_total_b": mdl.get("total_params_b"),
                "params_active_b": mdl.get("active_params_b"),
                "layers": n_layers,
                "experts": num_experts,
                "topk": topk,
            },
            "nodes": [{
                "id": node_id,
                "role": "coordinator",
                "kind": kind,
                "backend": kind,
                "label": node_label,
                "device": chip,
                "memory_gb": mem_tot,
                "memory_limit_gib": mem_lim,
                "memory_used_gib": peak_gib,
                "simulated": False,
            }],
            "links": [],
            "placement": {
                "mode": "standalone",
                "policy": "local",
                "local_layers": n_layers,
                "remote_layers": 0,
                "layers": [{"layer": i, "experts": {node_id: 1}} for i in range(n_layers)],
                "summary": f"Standalone single-node ({weights_str}, {n_layers}L local)",
            },
        },
        "metrics": norm_metrics,
        "provenance": doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {},
        "roofline": doc.get("roofline") if isinstance(doc.get("roofline"), dict) else {},
    }


def render_standalone_card_svg(
    doc: dict[str, Any],
    catalog_model: dict[str, Any] | None = None,
) -> str:
    """Render a 1200x675 Benchmark Summary Card SVG for a standalone baseline receipt."""
    return render_summary_card_svg(normalize_standalone_baseline_for_card(doc, catalog_model))


def render_standalone_fidelity_svg(
    doc: dict[str, Any],
    catalog_model: dict[str, Any] | None = None,
) -> str | None:
    """Render a per-arm Fidelity Card SVG for a standalone baseline if metrics.fidelity is present."""
    run = normalize_standalone_baseline_for_card(doc, catalog_model)
    if _extract_fidelity(run) is None:
        return None
    return render_fidelity_card_svg(run)
