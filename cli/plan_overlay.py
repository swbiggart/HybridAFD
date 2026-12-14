# SPDX-License-Identifier: Apache-2.0
"""Offline Horizon views of already-decided local reports. No score or verdict logic."""
from __future__ import annotations

import os

from cli.plan_reports import SPEED_AXES

try:
    from cli import horizon_tui as h
except ImportError:  # Plain-text rendering is also available in exports without Horizon.
    h = None

_AXIS = dict(zip(SPEED_AXES, ("C=1", "C=8 agg", "32K cold")))
_KL = "mean_kl_coarsened_lb"


def _short(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n-1] + "…"


def _fmt(v, places=1, scale=1):
    if v is None:
        return "—"
    x = v * scale
    if abs(x) >= 1e5 or 0 < abs(x) < 0.5 * 10**(-places):
        return f"{x:.2g}"
    return f"{x:.{places}f}"


def _kl(v, places=4):
    s = _fmt(v, places)
    return s[1:] if s.startswith("0.") else s


def _ci(bounds, *, kl=False, scale=1):
    if not bounds:
        return "—"
    return "[" + ",".join(_kl(x, 3) if kl else _fmt(x, 1, scale) for x in bounds) + "]"


def _p(v):
    return "pending" if v is None else "<.001" if v < .001 else f"{v:.4g}".removeprefix("0")


def _badge(view):
    badges = []
    if view["synthetic"]:
        badges.append("SYNTH")
    if view["hardware"].get("simulated") or any(p["source"] == "sim" for p in view.get("points", [])):
        badges.append("SIM")
    return " · ".join(badges) or "offline"


def _guards(p):
    def flag(key):
        state = p.get("guards", {}).get(key, "NOT_VERIFIED")
        return "?" if state == "NOT_VERIFIED" else state
    return f"swap {flag('swap_status')} · draft SHA {flag('draft_sha_status')}"


def _profile_line(p):
    k = p.get("local_layers")
    return f"{p.get('quant_cuda') or '—'} / {p.get('quant_mac') or '—'} · K={k if k is not None else '—'}"


def _point_value(p):
    band = p.get("band_pct")
    rate = _fmt(p["speed"])
    return rate + (f" ±{band:g}%" if band is not None else "")


def _counterpart(p):
    return ("? unmeasured" if p.get("fidelity_status") == "unmeasured" else
            {"inside_floor": "inside floor", "above_floor": "above floor"}.get(p.get("floor_verdict"), "no call"))


def _row(cv, y, label, body, token="INK2"):
    cv.put(y, 2, _short(label, 7), "INK3")
    cv.put(y, 10, _short(body, 85), token)


def _scatter(cv, view):
    points, frontier = view["points"], view["frontier"]
    floor = view["profiles"].get(view.get("floor_slug"), {})
    cv.axis = dict(row=13, kind="kl")
    if not points:
        cv.put(7, 10, "No comparable speed and KL pairs", "WARN")
        _row(cv, 13, "KL LB", "—")
        return
    speeds = [p["speed"] for p in points]
    y0, y1 = min(speeds), max(speeds)
    x1 = max(p["kl"] for p in points) or 1.0
    for i in (0, 1, 2):
        y = y0 + (y1 - y0) * (i / 2)
        if i == 1 or y0 != y1:
            cv.put(12 - i*4, 1, _short(_fmt(y, 0), 8).rjust(8), "INK3")
    cv.put(5, 2, "tok/s", "INK3")
    cv.put(13, 2, "KL LB", "INK3")
    for i in range(5):
        cv.put(13, 10 + 12*i, _short(_kl(x1 * (i/4), 3), 7), "INK3")
    occupied = {}
    for point in points:
        name = point["id"]
        x = 10 + round(48 * (point["kl"] / x1))
        y = 12 - round(8 * ((point["speed"] - y0) / (y1 - y0))) if y1 != y0 else 8
        mark, color = "•", "INK3"
        if name in frontier:
            order = frontier.index(name) + 1
            mark, color = (str(order) if order < 10 else "◆"), "METAL_0"
        if name == view["floor_slug"]:
            mark, color = "F", "CUDA_0"
        occupied[y, x] = (":", "INK1") if (y, x) in occupied else (mark, color)
    for (y, x), (mark, color) in occupied.items():
        cv.put(y, x, mark, color, bold=True)
    cv.put(13, 66, "nats vs " + _short(view["base_slug"], 21), "INK3")
    cv.put(14, 2, "floor", "INK3")
    if floor.get(_KL) is None or floor.get("fidelity_status") == "unmeasured":
        cv.put(14, 10, "—", "INK3")
        return
    low, high = floor.get("kl_ci95", (floor[_KL], floor[_KL]))
    line = [" "] * 50
    lo, mid, hi = [round(48 * (min(x, x1) / x1)) for x in (low, floor[_KL], high)]
    for x in range(lo, hi + 1):
        line[x] = "├" if x == lo else "┤" if x == hi else "─"
    line[mid] = "●"
    if high > x1 or floor[_KL] > x1:
        line[-1] = "▸"
    cv.put(14, 10, "".join(line), "CUDA_0")
    cv.put(14, 66, _short(f"CI {_ci(floor.get('kl_ci95'), kl=True)} · {_kl(floor[_KL])}", 29), "INK2")


def _pareto(cv, view, focus):
    points = {p["id"]: p for p in view["points"]}
    badge, axis = _badge(view), _AXIS[view["speed_metric"]]
    source = " / ".join(sorted({p["source"] for p in points.values()})) or "unavailable"
    profiles = view["profiles"]
    name = focus if focus in profiles else view["fastest"] or next(iter(profiles))
    point, p = points.get(name), profiles[name]
    rig = " + ".join(v for v in (view["hardware"].get("gpu"), view["hardware"].get("mac")) if v)
    h._draw_header(cv, 0, model=f"{badge} · {view['model']}", rig="",
                   right_parts=[(f"● PLAN  pareto {len(points)}/{len(profiles)}", "INK1", True)])
    link = view["hardware"].get("link")
    if rig and rig.isascii() and (not link or link.isascii()):
        cv.put(1, 10, _short(rig + " · " + (link or "—"), 85), "INK3")
    _row(cv, 2, "32K PF" if axis == "32K cold" else axis, f"{badge} · {source}", "METAL_0")
    if point:
        value = point["speed"]
        hero = _fmt(value, 0 if value >= 1000 else 1)
        if len(hero) <= 6 and "e" not in hero:
            caption = f"{axis} tok/s · {point['source']}"
            h._draw_right_hero(cv, row_top=2, txt=hero, token="INK1",
                               caps_opts=[[(caption, "INK2")], [(f"tok/s · {point['source']}", "INK2")]])
        else:
            cv.right(4, [(hero, "INK1")])
            cv.right(5, [(f"tok/s · {point['source']}", "INK2")])
    else:
        cv.right(4, [("— unavailable", "INK3")])
    _scatter(cv, view)
    for y, line in enumerate((
        "◆ " + name, _profile_line(p),
        f"KL LB {_kl(p[_KL])} {_ci(p.get('kl_ci95'), kl=True)}" if point else view["excluded"][name].replace("_", " "),
        "— unmeasured" if p.get("fidelity_status") == "unmeasured" else
        f"p-eq {_kl(p['prompt_equal_mean_kl'])} · top-1 " +
        (_fmt(p["top1_agreement_pct"]) + "%" if p["top1_agreement_pct"] is not None else "—"),
        _guards(p), _counterpart(p),
    ), 7):
        cv.put(y, 66, _short(line, 29), "INK1" if y == 7 else "INK2")
    cv.put(15, 10, "◆ frontier · • dominated · : coincident · F same-quant floor", "INK3")
    cv.put(16, 2, "pareto", "INK3")
    cv.put(16, 10, f"{badge} · {source} · exploratory", "METAL_0")
    for i, slug in enumerate(view["frontier"][:4]):
        pt = points[slug]
        tag = "" if source == pt["source"] else " " + pt["source"]
        value = _point_value(pt)
        ident = _short(slug, max(6, 30 - len(value) - len(tag)))
        body = f"{i+1} {ident:12} {value:>6}  {_kl(pt['kl'])}{tag}"
        cv.put(17 + i % 2, 10 + (i // 2)*43, _short(body, 42), "INK1" if name == slug else "INK2")
    warnings = []
    if "unexercised_twin" in view["excluded"].values():
        warnings.append("? unmeasured twin · path unexercised")
    if p["effective_prompt_clusters"] is not None:
        warnings.append(f"N_eff {_fmt(p['effective_prompt_clusters'], 2)}")
    if warnings:
        low = p["effective_prompt_clusters"] is not None and p["effective_prompt_clusters"] < 3
        _row(cv, 19, "support", " · ".join(warnings), "WARN" if low else "INK3")
    m = view["holm_family"]["m"]
    _row(cv, 20, "guards", f"{badge} · {source} · Holm m={m} · no recommendation · {view['conclusion']}", "WARN")
    cv.put(21, 1, "C=1 / C=8 / 32K cold · --speed-metric", "INK3")
    cv.right(21, [("L1 ● · offline", "INK3")])


def _repeat(controls):
    for suite, ref in controls.items():
        if ref and ref["status"] == "discordant_reference":
            return (f"{suite} reference drift {_fmt(ref['delta_pp'])} pp {_ci(ref['delta_ci95_pp'])}"
                    f" · raw p {_p(ref['mcnemar_p_raw'])} · inconclusive")
    if not all(controls.values()):
        return "pending · no repeat QC for one or more suites"
    return "observed · repeat QC separate from the Holm family"


def _mde_values(mde):
    return f"{_fmt(mde['psi_10'])}/{_fmt(mde['psi_15'])}" if mde else "—"


def _assumptions(mde):
    n = mde["comparisons"]
    return (f"ψ .10/.15 · two-sided α={mde['alpha']:g} · power {mde['power']:g}"
            f" · {n} comparison{'s' if n != 1 else ''}")


def _cells(cv, y, columns, values, token="INK2", *, stop=96):
    for start, end, value in zip(columns, (*columns[1:], stop + 1), values):
        cv.put(y, start, _short(value, end - start - 1), token)


def _deck(cv, view, focus):
    badge = _badge(view)
    profiles, finalists = view["profiles"], view["finalists"]
    name = focus if focus in finalists else next(iter(finalists))
    stage = "complete" if view["status"] == "complete" else "pending"
    base = view["base_slug"]
    labels = list(dict.fromkeys([base, *finalists]))
    if len(labels) > 5:
        labels = labels[:5] if name in labels[:5] else [*labels[:4], name]
    h._draw_header(cv, 0, model=f"{badge} · {len(finalists)} finalists", rig=f"base {base}",
                   right_parts=[(f"● PLAN  S2 {stage.upper()}", "INK1", True)])
    cv.axis = dict(row=12, kind="suite")
    # Keep columns 70–71 clear for the shared hero gutter even when the full CI is populated.
    cols = (2, 16, 28, 33, 39, 45, 51, 58)
    _cells(cv, 2, cols, (badge, "CUDA / Mac", "K", "C=1", "C=8", "32K", "KL LB", "95% CI"), "INK3", stop=70)
    _cells(cv, 2, (73, 89), ("Stage 1", "top-1"), "INK3")
    for y, slug in enumerate(labels, 3):
        p = profiles.get(slug, {})
        if name == slug:
            cv.put(y, 1, "▸", "METAL_0")
        speeds = []
        for metric in SPEED_AXES:
            pt = p.get("speed", {}).get(metric)
            speeds.append(("~" if pt["source"] == "projected" else "") + _fmt(pt["speed"], 0) if pt else "—")
        measured = p.get(_KL) is not None and p.get("fidelity_status") != "unmeasured"
        verdict = _counterpart(p) if p else "unavailable"
        if measured and slug == base:
            verdict = "reference"
        elif measured and slug == view.get("floor_slug"):
            verdict = "K-split floor"
        quant = f"{p.get('quant_cuda') or '—'}/{p.get('quant_mac') or '—'}" if p else "—"
        k = p.get("local_layers")
        token = "INK1" if name == slug else "INK2"
        _cells(cv, y, cols, (slug, quant, str(k) if k is not None else "—", *speeds,
                             _kl(p[_KL]) if measured else "—", _ci(p.get("kl_ci95"), kl=True) if measured else "—"),
               token, stop=70)
        top = p.get("top1_agreement_pct")
        _cells(cv, y, (73, 89), (verdict, _fmt(top) + "%" if measured and top is not None else "—"), token)
    cv.put(8, 2, "~ projected · C=8 aggregate · 32K cold prefill · KL lower bound in nats"
           if profiles else "Stage 1 profiles unavailable in this deck", "INK3")
    floor = profiles.get(view.get("floor_slug"))
    _row(cv, 9, "floor", (f"same-quant K split · {_kl(floor[_KL])} LB · {_kl(floor['prompt_equal_mean_kl'])} "
                          f"prompt-eq · N_eff {_fmt(floor['effective_prompt_clusters'], 2)}") if floor else "— unavailable")
    pair = next((p for p in view.get("pairwise_kl_tests", []) if name in (p["a"], p["b"])
                 and all(profiles.get(p[k], {}).get("fidelity_status") != "unmeasured" for k in ("a", "b"))), None)
    _row(cv, 10, "sign", (f"{pair['a']} vs {pair['b']} {pair['a_wins']}–{pair['b_wins']} · raw {_p(pair['p_raw'])} "
                          f"· Holm {_p(pair['p_holm'])} (m={view['screen_family']['m']}) "
                          f"· {pair['verdict'].replace('_', ' ')}") if pair else "— unavailable")
    m = view["holm_family"]["m"]
    _row(cv, 11, "stage 2", f"{badge} · Holm m={m} · {name}", "INK1")
    cols = (2, 17, 22, 29, 43, 50, 66, 74, 85)
    _cells(cv, 12, cols, ("suite", "n", "score", "Wilson 95%", "Δ pp", "paired 95% pp", "Holm", "MDE pp", "outcome"), "INK3")
    assumptions = set()
    for y, (suite, row) in enumerate(list(finalists[name].items())[:4], 13):
        mde = row.get("mde_pp")
        if mde:
            assumptions.add(_assumptions(mde))
        pending = row["score"] is None
        score = "—" if pending else _fmt(row["score"], scale=100) + "%"
        outcome = "no call" if row["conclusion"] == "inconclusive" else row["conclusion"]
        _cells(cv, y, cols, (suite, str(row.get("n") or row.get("n_expected") or "—"), score,
                             _ci(row["wilson95"], scale=100), _fmt(row["delta_pp"]), _ci(row["delta_ci95_pp"]),
                             _p(row["p_holm"]), _mde_values(mde), "pending" if pending else outcome))
    _row(cv, 17, "repeat", _repeat(view["references"]), "INK2")
    _row(cv, 18, "result", f"No recommendation · {view['conclusion']} · {view['completed_comparisons']}/{m} paired")
    if assumptions:
        _row(cv, 19, "MDE pp", next(iter(assumptions)) if len(assumptions) == 1 else "Per-suite assumptions in --json")
    _row(cv, 20, "guards", f"{badge} · {_guards(profiles.get(name, {}))} · {view['conclusion']}", "WARN")
    cv.put(21, 1, "McNemar exact · individual paired 95% intervals in pp", "INK3")
    cv.right(21, [("L1 ● · offline", "INK3")])


def layout_plan_overlay(payload, *, focus=None):
    cv = h._Canvas(h.HORIZON_WIDTH)
    cv.ensure_rows(h.HORIZON_HEIGHT)
    if "fidelity_pareto" in payload:
        _pareto(cv, payload["fidelity_pareto"], focus)
    else:
        _deck(cv, payload["finalist_deck"], focus)
    return cv


def render_plan_overlay(payload, *, focus=None, color_mode="none", theme="dark", output_format="ansi"):
    cv = layout_plan_overlay(payload, focus=focus)
    if output_format == "svg":
        return h.canvas_to_svg(cv, theme=theme, aria_label="HybridAFD offline plan evaluation")
    if output_format == "plain" or "NO_COLOR" in os.environ:
        color_mode = "none"
    lines = h._canvas_to_ansi(cv, color_mode, theme).split("\n")
    # Keep trailing cell budgets identical across plain text and stripped ANSI.
    return "\n".join(line + " " * next((i for i, cell in enumerate(reversed(row)) if cell), cv.width)
                     for line, row in zip(lines, cv.rows))


def format_overlay(payload):
    """Noninteractive output includes the rows beyond the fixed terminal viewport."""
    if "fidelity_pareto" in payload:
        v = payload["fidelity_pareto"]
        title = f"{v['model']} · coarsened KL LB vs {v['base_slug']} · {_AXIS[v['speed_metric']]} tok/s"
        lines = [f"HybridAFD Offline Fidelity · {_badge(v)} · {title}"]
        for p in v["points"]:
            slug = p["id"]
            profile = v["profiles"][slug]
            status = "frontier" if slug in v["frontier"] else "dominated"
            lines.append(f"  {slug} · {_point_value(p)} {p['source']} · KL LB {_kl(p['kl'])} "
                         f"{_ci(profile.get('kl_ci95'), kl=True)} · {status} · {_guards(profile)}")
        for name, reason in v["excluded"].items():
            lines.append(f"  {name} · excluded · {reason.replace('_', ' ')}")
    else:
        v = payload["finalist_deck"]
        lines = [f"HybridAFD Offline Finalists · {_badge(v)} · {v['status']} · base {v['base_slug']}",
                 f"  McNemar exact · Holm m={v['holm_family']['m']} · individual paired 95% intervals in pp"]
        for name, results in v["finalists"].items():
            lines.append(f"  {name} · {_guards(v['profiles'].get(name, {}))}")
            for suite, row in results.items():
                n = row.get("n") or row.get("n_expected") or "—"
                if row["score"] is None:
                    lines.append(f"    {suite} · n={n} · pending · Holm pending")
                else:
                    lines.append(f"    {suite} · n={n} · {_fmt(row['score'], scale=100)}% Wilson {_ci(row['wilson95'], scale=100)}"
                                 f" · Δ {_fmt(row['delta_pp'])} pp {_ci(row['delta_ci95_pp'])}"
                                 f" · raw {_p(row['vs_base']['mcnemar_p_raw'])} · Holm {_p(row['p_holm'])}"
                                 f" · {row['conclusion']}")
                if row.get("mde_pp"):
                    lines.append(f"      MDE {_mde_values(row['mde_pp'])} pp · {_assumptions(row['mde_pp'])}")
        lines.append("  Repeat · " + _repeat(v["references"]))
    lines.append(f"  {_badge(v)} · no recommendation · {v['conclusion']}")
    return "\n".join(lines)
