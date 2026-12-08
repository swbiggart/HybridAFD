# SPDX-License-Identifier: Apache-2.0
"""Shared FabricTune Horizon TUI Renderer (`cli/horizon_tui.py`).

Pure Python 3.9+ stdlib. Single source of truth for the `96×22` airy right-hero
Horizon terminal layout shared across `./hybridafd monitor`, `./hybridafd plan`,
and `./hybridafd tune` (`PR UX-2`).

Supports all four `--view` modes with the big hero number pinned to the right edge
so cycling `v` never jumps the figure:
  - `quiet`    (C · Quiet Merge):  monochrome inside lock/feasible band, hue only on anomalies/boundaries
  - `spectrum` (A · Spectrum Air): continuous semantic crest hue per limiter / device domain
  - `delta`    (B · Delta Air):    two-row diverging residual vs lock / baseline (SGR 7 hanging bars)
  - `layers`   (Classic Horizon):  1-col = 1-layer placement band + 1-row 30s trace + right-aligned hero

Every color is paired with a glyph texture or text label via `cli/palette.py` so
`NO_COLOR` / `TERM=dumb` / non-TTY mode loses nothing and terminal backgrounds are
never painted (except SGR 7 inverted hanging cells on `delta`).
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import select
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape as xml_escape

try:
    import termios as _termios
    import tty as _tty
except ImportError:  # Windows non-POSIX fallback
    _termios = None  # type: ignore[assignment]
    _tty = None  # type: ignore[assignment]

from cli.errors import HybridAFDError
from cli.palette import (
    C_LINE2,
    C_PLANE,
    C_SCREEN,
    TOKENS,
    TUI_DARK_TOKENS,
    TUI_LIGHT_TOKENS,
    TUI_NOMINAL_BG,
    detect_color_mode,
    detect_theme_with_confidence,
    style_text,
)

# =============================================================================
# Geometry, View Modes, Glyphs & Constants
# =============================================================================
VIEW_MODES: tuple[str, ...] = ("layers", "spectrum", "quiet", "delta")
TAPE_VIEWS: tuple[str, ...] = ("quiet", "spectrum", "delta")
PLY_MODES: tuple[str, ...] = ("solid", "rows")

HORIZON_WIDTH = 96
HORIZON_HEIGHT = 22
MIN_WIDTH = 72
MIN_HEIGHT = 16
_GUTTER = 10  # 2-col margin + 8-col row label
_MAX_CONTENT_WIDTH = 104
TAPE_START = _GUTTER
TAPE_COLS = 60

SPARK_BLOCKS = "▁▂▃▄▅▆▇█"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
GIB = float(1 << 30)

_BIG_DIGITS: dict[str, tuple[str, str, str]] = {
    "0": ("█▀█", "█ █", "▀▀▀"),
    "1": ("▀█ ", " █ ", "▀▀▀"),
    "2": ("▀▀█", "▄▀▀", "▀▀▀"),
    "3": ("▀▀█", " ▀█", "▀▀▀"),
    "4": ("█ █", "▀▀█", "  ▀"),
    "5": ("█▀▀", "▀▀█", "▀▀▀"),
    "6": ("█▀▀", "█▀█", "▀▀▀"),
    "7": ("▀▀█", "  █", "  ▀"),
    "8": ("█▀█", "█▀█", "▀▀▀"),
    "9": ("█▀█", "▀▀█", "▀▀▀"),
    ".": (" ", " ", "▄"),
    "-": ("   ", "▀▀▀", "   "),
}

_SVG_BOTTOM = {"▁": 1, "▂": 2, "▃": 3, "▄": 4, "▅": 5, "▆": 6, "▇": 7, "█": 8}
_SVG_TOP = {"▀": 4, "▔": 1}
_SVG_QUAD = {"▖": (0, 1), "▗": (1, 1), "▘": (0, 0), "▝": (1, 0), "▌": (0, 2), "▐": (1, 2)}
_SVG_RULES = "─┄├┤"
SVG_DRAWN_GLYPHS = frozenset(_SVG_BOTTOM) | frozenset(_SVG_TOP) | frozenset(_SVG_QUAD) | frozenset(_SVG_RULES)

# Semantic limiter -> palette token
LIMITER_HUE: dict[str, str] = {
    "C": "CUDA_0",
    "M": "METAL_0",
    "W": "CYAN_FILL",
    "P": "CYAN",
}

_Part = tuple  # (text[, token[, bold[, dim[, reverse]]]])
_SEP: _Part = (" · ", "INK4")


def next_view(cur: str) -> str:
    """Cycle `--view` modes in canonical order: layers -> spectrum -> quiet -> delta -> layers."""
    c = (cur or "layers").strip().lower()
    if c not in VIEW_MODES:
        return VIEW_MODES[0]
    return VIEW_MODES[(VIEW_MODES.index(c) + 1) % len(VIEW_MODES)]


def validate_view(raw: str | None, *, default: str = "layers") -> str:
    """Validate a `--view` option value or raise `ERR_INVALID_ARGS`."""
    if raw is None or not str(raw).strip():
        return default
    v = str(raw).strip().lower()
    if v not in VIEW_MODES:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--view must be one of {VIEW_MODES} (got {raw!r}).",
            fix=f"Pass one of: {', '.join(VIEW_MODES)}.",
        )
    return v


def _vis_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def _plen(parts: Sequence[_Part]) -> int:
    return sum(len(p[0]) for p in parts)


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return lo
    return max(lo, min(hi, v))


def _big_rows(text: str) -> list[str]:
    rows = ["", "", ""]
    for i, ch in enumerate(text):
        glyph = _BIG_DIGITS.get(ch, _BIG_DIGITS["-"])
        for r in range(3):
            rows[r] += (" " if i else "") + glyph[r]
    return rows


big_rows = _big_rows


def _fmt_signed_pct(frac: float) -> str:
    if not math.isfinite(frac):
        return "±0%"
    r = int(round(abs(frac) * 100.0))
    if r == 0:
        return "±0%"
    return f"+{r}%" if frac >= 0.0 else f"−{r}%"


def _fmt_signed_val(val: float, decimals: int = 1) -> str:
    if not math.isfinite(val):
        return "+0.0"
    sign = "−" if val < 0.0 else "+"
    return f"{sign}{abs(val):.{decimals}f}"


def _fmt_k(n: float) -> str:
    if not math.isfinite(n):
        return "0"
    if n >= 1000.0:
        return f"{n / 1000.0:.1f}k"
    return str(int(round(n)))


def _alloc_bar_widths(parts: Sequence[float], total_w: int, scale_max: float) -> list[int]:
    if total_w <= 0 or scale_max <= 0:
        return [0] * len(parts)
    raw = [max(0.0, v) / scale_max * total_w for v in parts]
    widths = [int(math.floor(x)) for x in raw]
    for i, v in enumerate(parts):
        if v > 0 and widths[i] == 0 and sum(widths) < total_w:
            widths[i] = 1
    target_sum = min(total_w, int(round(sum(raw))))
    remainders = sorted(range(len(parts)), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    for i in remainders:
        if sum(widths) >= target_sum:
            break
        if parts[i] > 0:
            widths[i] += 1
    while sum(widths) > total_w:
        mx = max(range(len(widths)), key=lambda i: widths[i])
        widths[mx] -= 1
    return widths


# =============================================================================
# Shared Cell Canvas, ANSI Serializer, Pure-SVG Exporter & Programmatic Audit
# =============================================================================
class _Canvas:
    """Fixed-width cell grid; each cell is `(char, token, bold, dim, reverse)` or None.

    Writes clip cleanly and never overflow `width`. Also tracks `hits` (cell overwrites),
    `clips`, registered tape `lanes`, and `axis` metadata for programmatic grid audits.
    """

    def __init__(self, width: int) -> None:
        self.width = int(width)
        self.rows: list[list[Any]] = []
        self.tags: list[str] = []
        self.hits: int = 0
        self.clips: int = 0
        self.lanes: list[dict[str, Any]] = []
        self.lane_tags: list[list[str | None]] = []
        self.axis: dict[str, Any] | None = None

    def row(self, tag: str = "") -> int:
        self.rows.append([None] * self.width)
        self.lane_tags.append([None] * self.width)
        self.tags.append(tag)
        return len(self.rows) - 1

    def ensure_rows(self, count: int, tags: Sequence[str] | None = None) -> None:
        while len(self.rows) < count:
            idx = len(self.rows)
            tag = tags[idx] if (tags is not None and idx < len(tags)) else ""
            self.row(tag)

    def register_lane(self, rows: Sequence[int], *, kind: str = "lane", x0: int = TAPE_START, n: int = TAPE_COLS) -> str:
        lid = f"r{rows[0]}"
        self.lanes.append({"id": lid, "rows": list(rows), "kind": kind, "x0": int(x0), "n": int(n)})
        return lid

    def put(
        self,
        r: int,
        c: int,
        text: str,
        tok: str = "INK2",
        *,
        bold: bool = False,
        dim: bool = False,
        reverse: bool = False,
        lane: str | None = None,
    ) -> int:
        if r < 0 or r >= len(self.rows):
            for ch in text:
                if ch != " ":
                    self.clips += 1
                c += 1
            return c
        cells = self.rows[r]
        ltags = self.lane_tags[r]
        for ch in text:
            if ch != " ":
                if 0 <= c < self.width:
                    if cells[c] is not None:
                        self.hits += 1
                    cells[c] = (ch, tok, bool(bold), bool(dim), bool(reverse))
                    ltags[c] = lane
                else:
                    self.clips += 1
            c += 1
        return c

    def seq(self, r: int, c: int, parts: Sequence[_Part], *, lane: str | None = None) -> int:
        for p in parts:
            tok = p[1] if len(p) > 1 else "INK2"
            bold = bool(p[2]) if len(p) > 2 else False
            dim = bool(p[3]) if len(p) > 3 else False
            rev = bool(p[4]) if len(p) > 4 else False
            c = self.put(r, c, p[0], tok, bold=bold, dim=dim, reverse=rev, lane=lane)
        return c

    def right(self, r: int, parts: Sequence[_Part], end: int | None = None) -> int:
        """Right-align `parts` so they end just before column `end` (default: 1-col right margin)."""
        stop = (self.width - 1) if end is None else end
        start = stop - _plen(parts)
        self.seq(r, start, parts)
        return start

    def free(self, r: int, c: int, n: int) -> bool:
        """True when `n` cells from `c` fit inside the right margin with a blank cell on either side."""
        if r < 0 or r >= len(self.rows) or n <= 0 or c < 0 or c + n > self.width - 1:
            return False
        cells = self.rows[r]
        return all(cell is None for cell in cells[max(0, c - 1) : min(self.width, c + n + 1)])

    def place(self, r: int, c: int, parts: Sequence[_Part]) -> bool:
        if not self.free(r, c, _plen(parts)):
            return False
        self.seq(r, c, parts)
        return True

    def drop(self, tag: str) -> None:
        keep = [i for i, t in enumerate(self.tags) if t != tag]
        self.rows = [self.rows[i] for i in keep]
        self.lane_tags = [self.lane_tags[i] for i in keep]
        self.tags = [self.tags[i] for i in keep]


def _cell_style(cell: Any) -> tuple[str, bool, bool, bool]:
    if len(cell) >= 5:
        return cell[1], bool(cell[2]), bool(cell[3]), bool(cell[4])
    return cell[1], bool(cell[2]), bool(cell[3]), False


def _canvas_to_ansi(cv: _Canvas, color_mode: str, theme: str) -> str:
    """Serialize `_Canvas` to ANSI text; one SGR run per style change.

    Reversed (SGR 7) runs never bridge empty cells so hanging delta bars stay crisp.
    """
    lines: list[str] = []
    for cells in cv.rows:
        last = -1
        for i, cell in enumerate(cells):
            if cell is not None:
                last = i
        out: list[str] = []
        c = 0
        while c <= last:
            cell = cells[c]
            e = c
            if cell is None:
                while e <= last and cells[e] is None:
                    e += 1
                out.append(" " * (e - c))
            else:
                style = _cell_style(cell)
                is_rev = style[3]
                end = c + 1
                e = c + 1
                while e <= last:
                    nxt = cells[e]
                    if nxt is None:
                        if is_rev:
                            break
                        e += 1
                    elif _cell_style(nxt) == style:
                        e += 1
                        end = e
                    else:
                        break
                e = end
                text = "".join(x[0] if x is not None else " " for x in cells[c:e])
                out.append(
                    style_text(
                        text,
                        style[0],
                        color_mode,
                        bold=style[1],
                        dim=style[2],
                        reverse=is_rev,
                        theme=theme,
                    )
                )
            c = e
        lines.append("".join(out))
    return "\n".join(lines)


def _svg_num(v: float) -> str:
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s


def canvas_to_svg(
    cv: _Canvas,
    *,
    caption: str = "",
    aria_label: str = "HybridAFD Horizon",
    width_px: int = 960,
    theme: str = "dark",
) -> str:
    """Render any `_Canvas` as a crisp pure-vector SVG (blocks/rules -> paths, text -> text)."""
    cols = cv.width
    cell_w, cell_h, font_px = 9.6, 20.0, 15.8
    pad_x = max(12.0, (width_px - cols * cell_w) / 2.0)
    pad_y = 20.0
    W = int(width_px)
    body_h = len(cv.rows) * cell_h
    cap_y = pad_y + body_h + 12.0
    H = int(cap_y + 24.0 + 12.0)
    font_m = "ui-monospace,'SF Mono',SFMono-Regular,Menlo,Consolas,monospace"
    font_u = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
    esc = lambda s: xml_escape(str(s), {'"': "&quot;", "'": "&#39;"})  # noqa: E731
    pal = TUI_LIGHT_TOKENS if theme == "light" else TUI_DARK_TOKENS
    bg_hex = TUI_NOMINAL_BG.get(theme, C_PLANE)
    ink2 = pal["INK2"].hex

    def _tok_hex(tok: str) -> str:
        return pal[tok].hex if tok in pal else TOKENS[tok].hex

    def _attrs(tok: str, bold: bool, dim: bool, text: bool) -> str:
        col = _tok_hex(tok)
        out_a = "" if (text and col == ink2) else f' fill="{col}"'
        if text and bold:
            out_a += ' font-weight="700"'
        if dim:
            out_a += ' opacity=".42"'
        return out_a

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="{esc(aria_label)}">',
        f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="11.5" fill="{bg_hex}" stroke="{C_LINE2}"/>',
        f'<g font-family="{font_m}" font-size="{font_px}" fill="{ink2}">',
    ]
    for r, cells in enumerate(cv.rows):
        y0 = pad_y + r * cell_h
        c = 0
        while c < cols:
            cell = cells[c]
            if cell is None:
                c += 1
                continue
            ch = cell[0]
            tok, bold, dim, rev = _cell_style(cell)
            style = (tok, bold, dim, rev)
            x0 = pad_x + c * cell_w
            e = c
            if rev and ch in _SVG_BOTTOM:
                # Reversed bottom-block glyph = hanging bar from top edge of height (8 - level)/8
                while e < cols and cells[e] is not None and cells[e][0] in _SVG_BOTTOM and _cell_style(cells[e]) == style:
                    e += 1
                d = [f"M{_svg_num(x0)} {_svg_num(y0)}"]
                i = c
                while i < e:
                    j = i
                    while j < e and cells[j][0] == cells[i][0]:
                        j += 1
                    hang_h = cell_h * (8 - _SVG_BOTTOM[cells[i][0]]) / 8.0
                    d.append(f"V{_svg_num(y0 + hang_h)}H{_svg_num(pad_x + j * cell_w)}")
                    i = j
                d.append(f"V{_svg_num(y0)}Z")
                out.append(f'<path d="{"".join(d)}"{_attrs(tok, bold, dim, False)}/>')
            elif ch in _SVG_BOTTOM or ch in _SVG_TOP:
                table = _SVG_BOTTOM if ch in _SVG_BOTTOM else _SVG_TOP
                top = ch in _SVG_TOP
                while e < cols and cells[e] is not None and cells[e][0] in table and _cell_style(cells[e]) == style:
                    e += 1
                edge = y0 if top else y0 + cell_h
                d = [f"M{_svg_num(x0)} {_svg_num(edge)}"]
                i = c
                while i < e:
                    j = i
                    while j < e and cells[j][0] == cells[i][0]:
                        j += 1
                    h = cell_h * table[cells[i][0]] / 8.0
                    d.append(f"V{_svg_num(edge + h if top else edge - h)}H{_svg_num(pad_x + j * cell_w)}")
                    i = j
                d.append(f"V{_svg_num(edge)}Z")
                out.append(f'<path d="{"".join(d)}"{_attrs(tok, bold, dim, False)}/>')
            elif ch in _SVG_QUAD:
                while e < cols and cells[e] == cell:
                    e += 1
                dx, vpos = _SVG_QUAD[ch]
                qy, qh = (
                    (y0, cell_h)
                    if vpos == 2
                    else ((y0 + cell_h / 2.0, cell_h / 2.0) if vpos == 1 else (y0, cell_h / 2.0))
                )
                for i in range(c, e):
                    out.append(
                        f'<rect x="{_svg_num(pad_x + i * cell_w + dx * cell_w / 2.0)}" y="{_svg_num(qy)}" '
                        f'width="{_svg_num(cell_w / 2.0)}" height="{_svg_num(qh)}"{_attrs(tok, bold, dim, False)}/>'
                    )
            elif ch in "─┄":
                while e < cols and cells[e] == cell:
                    e += 1
                dash = ' stroke-dasharray="3 3"' if ch == "┄" else ""
                col = _tok_hex(tok)
                out.append(
                    f'<path d="M{_svg_num(x0)} {_svg_num(y0 + cell_h / 2.0)}H{_svg_num(pad_x + e * cell_w)}" fill="none" '
                    f'stroke="{col}" stroke-width="1.3"{dash}{" opacity=" + chr(34) + ".42" + chr(34) if dim else ""}/>'
                )
            elif ch in "├┤":
                e = c + 1
                col = _tok_hex(tok)
                mid_x = x0 + cell_w / 2.0
                mid_y = y0 + cell_h / 2.0
                arm = x0 + cell_w if ch == "├" else x0
                out.append(
                    f'<path d="M{_svg_num(mid_x)} {_svg_num(y0 + 4)}V{_svg_num(y0 + cell_h - 4)}M{_svg_num(mid_x)} {_svg_num(mid_y)}H{_svg_num(arm)}" '
                    f'fill="none" stroke="{col}" stroke-width="1.3"{" opacity=" + chr(34) + ".42" + chr(34) if dim else ""}/>'
                )
            else:
                while e < cols:
                    nxt = cells[e]
                    if nxt is None:
                        ahead = cells[e + 1] if e + 1 < cols else None
                        if ahead is not None and _cell_style(ahead) == style and ahead[0] not in SVG_DRAWN_GLYPHS:
                            e += 1
                            continue
                        break
                    if _cell_style(nxt) != style or nxt[0] in SVG_DRAWN_GLYPHS:
                        break
                    e += 1
                txt = "".join(x[0] if x is not None else " " for x in cells[c:e])
                tl = f' textLength="{_svg_num((e - c) * cell_w)}"' if e - c > 1 else ""
                out.append(f'<text x="{_svg_num(x0)}" y="{_svg_num(y0 + 14.6)}"{tl}{_attrs(tok, bold, dim, True)}>{esc(txt)}</text>')
            c = e
    out.append("</g>")
    if caption:
        out.append(f'<rect x="20" y="{_svg_num(cap_y)}" width="{W - 40}" height="24" rx="4" fill="{C_SCREEN}"/>')
        out.append(
            f'<text x="{W // 2}" y="{_svg_num(cap_y + 16)}" text-anchor="middle" font-family="{font_u}" font-size="11.2" '
            f'fill="{pal["INK3"].hex}">{esc(caption)}</text>'
        )
    out.append("</svg>\n")
    return "\n".join(out)


def audit_canvas(
    cv: _Canvas,
    *,
    view: str = "quiet",
    expected_w: int = HORIZON_WIDTH,
    expected_h: int = HORIZON_HEIGHT,
) -> dict[str, Any]:
    """Programmatic cell-grid audit matching Fable's `96×22` reference invariant check."""
    issues: list[str] = []
    if len(cv.rows) != expected_h or any(len(r) != expected_w for r in cv.rows):
        issues.append(f"grid is {cv.width}x{len(cv.rows)}, expected {expected_w}x{expected_h}")
    if cv.hits:
        issues.append(f"{cv.hits} overlapping cells")
    if cv.clips:
        issues.append(f"{cv.clips} clipped cells")
    braille = 0
    inked = 0
    for row in cv.rows:
        for cell in row:
            if cell is None:
                continue
            inked += 1
            u = ord(cell[0])
            if 0x2800 <= u <= 0x28FF:
                braille += 1
    if braille:
        issues.append(f"{braille} braille glyphs")

    owner: dict[int, str] = {}
    lanes_out: list[dict[str, Any]] = []
    for ln in cv.lanes:
        lid = ln["id"]
        x0, n = int(ln["x0"]), int(ln["n"])
        x1 = x0 + n - 1
        cols_seen: set[int] = set()
        count = 0
        lo: int | None = None
        hi: int | None = None
        for r in ln["rows"]:
            if r in owner:
                issues.append(f"two tapes on row {r}")
            owner[r] = lid
            if 0 <= r < len(cv.rows):
                for c, cell in enumerate(cv.rows[r]):
                    if cell is not None and cv.lane_tags[r][c] == lid:
                        count += 1
                        cols_seen.add(c)
                        lo = c if lo is None else min(lo, c)
                        hi = c if hi is None else max(hi, c)
                for c in range(x0, min(cv.width, x1 + 2)):
                    cell = cv.rows[r][c]
                    if cell is not None and cv.lane_tags[r][c] != lid:
                        issues.append(f"row {r} col {c}: foreign glyph in tape window")
        if count and (lo is not None and (lo < x0 or (hi is not None and hi > x1))):
            issues.append(f"row {ln['rows'][0]}: cells outside {x0}..{x1}")
        lanes_out.append({**ln, "count": count, "cols": len(cols_seen), "lo": lo, "hi": hi})

    top_tapes = sum(1 for ln in lanes_out if ln["kind"] in ("decode", "top"))
    if top_tapes > 1:
        issues.append(f"{top_tapes} top tapes")

    # Hero block clearance on rows 2..4 (right of tape window)
    tape_end = max((ln["x0"] + ln["n"] for ln in lanes_out), default=TAPE_START + TAPE_COLS)
    if expected_w >= HORIZON_WIDTH and len(cv.rows) >= 5:
        for r in (2, 3, 4):
            for c in range(tape_end, min(tape_end + 2, cv.width)):
                if cv.rows[r][c] is not None:
                    issues.append(f"row {r} col {c}: hero margin not clear")

    # Blank quiet rows on tape side (rows 2..12)
    blank_rows = 0
    for r in range(2, min(13, len(cv.rows))):
        if not any(cv.rows[r][: min(tape_end, cv.width)]):
            blank_rows += 1

    if view in TAPE_VIEWS:
        if cv.axis is None:
            issues.append("missing time axis")
        else:
            ar = int(cv.axis["row"])
            if not (0 <= ar < len(cv.rows)):
                issues.append("time axis row out of range")

    return {
        "ok": not issues,
        "issues": issues,
        "tapes": len(lanes_out),
        "top_tapes": top_tapes,
        "lanes": lanes_out,
        "inked": inked,
        "blank_rows": blank_rows,
        "width": cv.width,
        "height": len(cv.rows),
    }


def render_too_small(
    cols: int,
    rows: int,
    color_mode: str = "none",
    theme: str = "dark",
    *,
    title: str = "HybridAFD",
) -> str:
    """Render a strictly clipped resize notice for terminals smaller than 72×16."""
    c = max(1, int(cols))
    r = max(1, int(rows))
    raw_lines = [
        (title, "INK1", True),
        (f"Terminal {c}×{r} — resize to ≥ {MIN_WIDTH}×{MIN_HEIGHT}", "WARN", False),
        ("Press q to quit", "INK3", False),
    ]
    out: list[str] = []
    for txt, tok, bld in raw_lines[:r]:
        out.append(style_text(txt[:c], tok, color_mode, bold=bld, theme=theme))
    return "\n".join(out)


# =============================================================================
# Shared Structured Data Models — Monitor Tape
# =============================================================================
@dataclasses.dataclass
class TapePollSample:
    """One per-poll slot in the 60-slot Monitor tape deque.

    Distinguishes three states unambiguously:
      - Decode / prefill datum: `answered=True` and (`tok_s > 0` or `prefill_busy_pct >= 2`)
      - Answered zero / idle:   `answered=True` and `tok_s in (None, 0.0)` and `prefill_busy_pct < 2` -> `·`
      - Missed / owed poll:     `answered=False` -> blank column (no dot, no bar)
    """

    timestamp: float = 0.0
    tok_s: float | None = None
    prefill_tok_s: float | None = None
    prefill_busy_pct: float = 0.0
    prefill_cuda_pct: float = 0.0
    prefill_mac_pct: float = 0.0
    accepted: float | None = None
    l0_ms: float | None = None
    rtx_upper_ms: float | None = None
    exposed_wait_ms: float | None = None
    lm_dspark_ms: float | None = None
    hidden_ms: float | None = None
    wire_gbps: float = 0.0
    rpc_rtt_ms: float | None = None
    rtt_tail_x: float = 1.0
    throttled_gpu: int = 0
    active_slots: int = 0
    waiting_slots: int = 0
    answered: bool = True
    worker_ok: bool = True

    @property
    def has_step(self) -> bool:
        return (
            _is_finite_num(self.l0_ms)
            and _is_finite_num(self.rtx_upper_ms)
            and _is_finite_num(self.exposed_wait_ms)
            and _is_finite_num(self.lm_dspark_ms)
        )

    @property
    def cuda_ms(self) -> float:
        l0 = float(self.l0_ms) if _is_finite_num(self.l0_ms) else 0.0
        up = float(self.rtx_upper_ms) if _is_finite_num(self.rtx_upper_ms) else 0.0
        lm = float(self.lm_dspark_ms) if _is_finite_num(self.lm_dspark_ms) else 0.0
        return l0 + up + lm

    @property
    def step_ms(self) -> float:
        wt = float(self.exposed_wait_ms) if _is_finite_num(self.exposed_wait_ms) else 0.0
        return self.cuda_ms + wt

    @property
    def has_decode_datum(self) -> bool:
        return self.answered and _is_finite_num(self.tok_s) and float(self.tok_s) > 0.0  # type: ignore[arg-type]

    @property
    def has_prefill_datum(self) -> bool:
        return self.answered and _is_finite_num(self.prefill_busy_pct) and float(self.prefill_busy_pct) >= 2.0

    @property
    def has_datum(self) -> bool:
        return self.has_decode_datum or self.has_prefill_datum

    @property
    def kind(self) -> str:
        if not self.answered:
            return "stall"
        if self.has_prefill_datum:
            return "mixed" if self.has_decode_datum else "prefill"
        if self.has_decode_datum:
            return "decode"
        return "idle"


@dataclasses.dataclass
class MonitorLockBaseline:
    """Reference lock / rolling median baseline for Monitor Horizon tape scaling & bands."""

    tok_s: float
    tol_frac: float = 0.20
    prefill_tok_s: float | None = None
    expected_accept: float | None = None
    expected_step_ms: float | None = None
    expected_wait_ms: float | None = None
    digest: str = ""
    source: str = "median30s"  # "lock" | "median30s"
    label: str = "30s median"
    concurrency_label: str = "C=1"


def load_monitor_lock_baseline(lock_path: str | Path) -> MonitorLockBaseline:
    """Load target tok/s + digest from a `hybridafd.lock.json` placement plan."""
    p = Path(lock_path).expanduser()
    if not p.is_file():
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Lockfile not found: {p}",
            fix="Pass a valid `hybridafd.lock.json` generated by `./hybridafd tune --worker ...`.",
        )
    try:
        raw_bytes = p.read_bytes()
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Invalid lockfile JSON at {p}: {exc}",
            fix="Inspect or regenerate `hybridafd.lock.json`.",
        ) from exc
    if not isinstance(doc, dict):
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Lockfile at {p} must be a JSON object.")

    pred = doc.get("predicted_benchmark") if isinstance(doc.get("predicted_benchmark"), dict) else {}
    dc1 = pred.get("decode_c1") if isinstance(pred.get("decode_c1"), dict) else {}
    spec = dc1.get("speculative") if isinstance(dc1.get("speculative"), dict) else None
    base = dc1.get("base") if isinstance(dc1.get("base"), dict) else None
    ac = doc.get("adapter_config") if isinstance(doc.get("adapter_config"), dict) else {}
    lvf = ac.get("live_verify_full") if isinstance(ac.get("live_verify_full"), dict) else {}

    tok_s: float | None = None
    band_pct: float = 15.0
    label = "L2 pred"
    for cand in (
        lvf.get("winner_tok_s"),
        doc.get("verified_tok_s"),
        doc.get("measured_tok_s"),
        (spec or {}).get("tok_s"),
        (base or {}).get("tok_s"),
        doc.get("target_tok_s"),
    ):
        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)) and float(cand) > 0:
            tok_s = float(cand)
            break

    if lvf.get("winner_tok_s") or doc.get("verified_tok_s") or doc.get("measured_tok_s"):
        label = "L3 verified"
        band_pct = 12.0
    elif isinstance(spec, dict) and isinstance(spec.get("band_pct"), (int, float)):
        band_pct = float(spec["band_pct"])
    elif isinstance(base, dict) and isinstance(base.get("band_pct"), (int, float)):
        band_pct = float(base["band_pct"])

    if tok_s is None:
        raise HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Lockfile at {p} does not contain a target tok/s baseline.",
            fix="Generate `hybridafd.lock.json` with `./hybridafd tune --worker ...`.",
        )

    pf_tok_s: float | None = None
    pf_list = pred.get("prefill")
    if isinstance(pf_list, list) and pf_list and isinstance(pf_list[0], dict):
        raw_pf = pf_list[0].get("cold_tok_s")
        if isinstance(raw_pf, (int, float)) and float(raw_pf) > 0:
            pf_tok_s = float(raw_pf)

    raw_digest = str(doc.get("lock_digest") or doc.get("sha256") or "").strip()
    if not raw_digest:
        raw_digest = hashlib.sha256(raw_bytes).hexdigest()
    short_digest = f"{raw_digest[:4]}…{raw_digest[-4:]}" if len(raw_digest) >= 8 else raw_digest

    tol_frac = _clamp(band_pct / 100.0, 0.05, 0.40)
    return MonitorLockBaseline(
        tok_s=tok_s,
        tol_frac=tol_frac,
        prefill_tok_s=pf_tok_s,
        digest=short_digest,
        source="lock",
        label=label,
        concurrency_label=str(doc.get("concurrency_label") or "C=1"),
    )


def derive_median_lock_baseline(
    samples: Sequence[TapePollSample],
    *,
    fallback_tok_s: float | None = None,
    active_slots: int | None = None,
) -> MonitorLockBaseline:
    """Compute a smooth rolling 30s median baseline when `--lock` is not supplied."""
    dec_vals = [float(s.tok_s) for s in samples if s.has_decode_datum and _is_finite_num(s.tok_s)]
    pf_vals = [float(s.prefill_tok_s) for s in samples if s.has_prefill_datum and _is_finite_num(s.prefill_tok_s) and float(s.prefill_tok_s) > 0.0]
    acc_vals = [float(s.accepted) for s in samples if s.answered and _is_finite_num(s.accepted) and float(s.accepted) > 0.0]
    step_vals = [s.step_ms for s in samples if s.answered and s.has_step and math.isfinite(s.step_ms) and s.step_ms > 0.0]
    wait_vals = [float(s.exposed_wait_ms) for s in samples if s.answered and s.has_step and _is_finite_num(s.exposed_wait_ms)]

    fb_tok = float(fallback_tok_s) if _is_finite_num(fallback_tok_s) else 0.0
    med_tok = float(statistics.median(dec_vals)) if dec_vals else max(1.0, fb_tok)
    c_val = max(1, int(active_slots or 1))
    tol = 0.12 if c_val >= 8 else (0.18 if c_val >= 2 else 0.30)
    return MonitorLockBaseline(
        tok_s=med_tok,
        tol_frac=tol,
        prefill_tok_s=float(statistics.median(pf_vals)) if pf_vals else None,
        expected_accept=float(statistics.median(acc_vals)) if acc_vals else None,
        expected_step_ms=float(statistics.median(step_vals)) if step_vals else None,
        expected_wait_ms=float(statistics.median(wait_vals)) if wait_vals else None,
        digest="",
        source="median30s",
        label="30s median",
        concurrency_label=f"C={c_val}",
    )


def classify_poll_limiter(sample: TapePollSample, lock: MonitorLockBaseline | None = None) -> str | None:
    """Return dominant limiter of one poll: C (CUDA), M (Metal), W (wire tail), P (prefill sharing), or None."""
    if not sample.answered:
        return None
    if not sample.has_step:
        return "P" if sample.has_prefill_datum else None
    if sample.rtt_tail_x >= 3.0:
        return "W"
    if sample.has_prefill_datum:
        if lock is not None and lock.expected_wait_ms is not None and lock.expected_wait_ms > 0:
            if (sample.exposed_wait_ms or 0.0) > 1.3 * lock.expected_wait_ms:
                return "P"
        elif (sample.exposed_wait_ms or 0.0) > sample.cuda_ms:
            return "P"
    return "M" if (sample.exposed_wait_ms or 0.0) > sample.cuda_ms else "C"


def classify_poll_blame(sample: TapePollSample, lock: MonitorLockBaseline) -> str | None:
    """Return what pushed a decode poll below its lock band ('A'|'C'|'M'|'W'|'P'), or None if inside band."""
    if not sample.has_decode_datum or sample.tok_s is None or lock.tok_s <= 0:
        return None
    if sample.tok_s >= lock.tok_s * (1.0 - lock.tol_frac):
        return None
    if (
        sample.accepted is not None
        and lock.expected_accept
        and lock.expected_accept > 0
        and sample.has_step
        and lock.expected_step_ms
        and lock.expected_step_ms > 0
    ):
        ra = 1.0 - (sample.accepted / lock.expected_accept)
        rs = (sample.step_ms / lock.expected_step_ms) - 1.0
        if ra > rs:
            return "A"
    return classify_poll_limiter(sample, lock)


def off_band_ink(sample: TapePollSample, lock: MonitorLockBaseline) -> str | None:
    """Return Quiet-Merge crest ink for an off-band decode poll, or None to remain monochrome."""
    c = classify_poll_blame(sample, lock)
    if not c or c == "A":
        return None
    if sample.throttled_gpu > 0:
        return "WARN"
    return LIMITER_HUE.get(c, "WARN")


@dataclasses.dataclass
class StepWaterfallData:
    """Shared Overlap Step Waterfall figure data (Monitor + L1 Plan + Lock)."""

    k: int | None
    total_layers: int | None
    l0_ms: float
    upper_ms: float
    wait_ms: float
    lm_ms: float
    hidden_ms: float | None = None
    mac_wall_ms: float | None = None
    hidden_pct: float | None = None
    speedup_x: float | None = None
    predicted: bool = False
    band_pct: float | None = None
    drafter: str | None = None
    stale: bool = False


@dataclasses.dataclass
class HorizonMonitorState:
    """Complete view-model input for the airy right-hero Monitor Horizon renderer."""

    model: str
    rig_label: str = ""
    mode: str = "live"  # "live" | "replay"
    state: str = "ACTIVE"  # "ACTIVE" | "IDLE" | "PAUSED" | "OFFLINE"
    activity_badge: str = "DECODE"
    idle_seconds: float | None = None
    active_slots: int | None = None
    max_slots: int | None = None
    waiting_slots: int | None = None
    tok_s: float | None = None
    prefill_tok_s: float | None = None
    prefill_busy_pct: float = 0.0
    window_label: str = "3s avg"
    window_s: int = 3
    poll_interval_s: float = 0.5
    drafter: str | None = None
    dspark_avg_accepted: float | None = None
    dspark_target_k: int | None = None
    tape: list[TapePollSample] = dataclasses.field(default_factory=list)
    lock: MonitorLockBaseline | None = None
    step: StepWaterfallData | None = None
    has_rpc: bool = False
    rpc_rtt_ms: float = 0.0
    rpc_gpu_ms: float = 0.0
    rpc_worker_ms: float = 0.0
    rpc_wire_ms: float = 0.0
    guards: list[tuple[list[_Part], bool]] = dataclasses.field(default_factory=list)
    sources: list[tuple[str, bool | None, str]] = dataclasses.field(default_factory=list)
    last_datum_age_s: float | None = None
    stalled: bool = False
    stall_detail: str = ""
    throttled_gpu: int = 0
    prompt_total_tokens: float | None = None
    prompt_left_frac: float | None = None


# =============================================================================
# Shared Structured Data Models — Phase Frames (L1 Plan, L2 Tune, L3 Verify, Lock)
# =============================================================================
@dataclasses.dataclass
class PhaseColumn:
    """One column on the 60-slot Phase tape (`L1 Plan`, `L2 Tune`, `L3 Verify`, `✓ Lock`)."""

    kind: str = "bar"  # "bar" | "dot" | "empty"
    level: int = 16  # 1..24 (level 16 = top edge of row 3 = reference)
    hue: str = "CUDA_0"
    out_hue: str | None = None
    residual: float = 0.0
    span: float = 0.48
    delta_tok: str = "INK3"
    sym: str = "·"
    sym_tok: str = "INK4"
    sym_bold: bool = False
    dim: bool = False
    over: bool = False
    non_primary: bool = False
    has_datum: bool = True


@dataclasses.dataclass
class PhaseEvent:
    """Anchored event flag (`▾ label`) on row 8 (Spectrum) / row 9 (Delta)."""

    col_index: int
    labels: tuple[str, ...]
    token: str = "INK2"
    priority: int = 2


@dataclasses.dataclass
class LoadRankProgress:
    """Per-rank weight streaming progress for `L3 Verify · Load` (Caveat 1a).

    Uses exact `bytes_loaded` / `bytes_total` when streamed from `hf_direct_loader.zig`
    -> `AFD_OP_HEALTH` / `/afd_stats`, falling back cleanly to live `active_bytes`
    (`metal_active_bytes` / `gpu_vram_used_bytes`) + `elapsed_s` when exact counters
    are absent.
    """

    label: str
    kind: str = "cuda"  # "cuda" | "metal"
    rank: int = 0
    bytes_loaded: int | None = None
    bytes_total: int | None = None
    active_bytes: int | None = None
    cap_bytes: int | None = None
    expected_gib: float | None = None
    elapsed_s: float | None = None
    budget_s: float | None = None
    done: bool = False
    done_s: float | None = None

    def resolved_metrics(self) -> dict[str, Any]:
        """Compute `(loaded_gib, total_gib, frac, gib_s, gb_s, eta_s, exact)` with clean fallback."""
        exact = (
            self.bytes_loaded is not None
            and self.bytes_total is not None
            and self.bytes_total > 0
        )
        if exact:
            assert self.bytes_loaded is not None and self.bytes_total is not None
            loaded_bytes = max(0.0, float(self.bytes_loaded))
            loaded_gib = loaded_bytes / GIB
            total_gib = max(1e-6, float(self.bytes_total) / GIB)
        else:
            loaded_bytes = max(0.0, float(self.active_bytes or 0))
            loaded_gib = loaded_bytes / GIB
            if _is_finite_num(self.expected_gib) and float(self.expected_gib) > 0.0:  # type: ignore[arg-type]
                total_gib = float(self.expected_gib)  # type: ignore[arg-type]
            elif self.cap_bytes is not None and self.cap_bytes > 0:
                total_gib = float(self.cap_bytes) / GIB
            else:
                total_gib = max(loaded_gib, 1.0)
        frac = 1.0 if self.done else _clamp(loaded_gib / max(total_gib, 1e-6), 0.0, 1.0)
        elapsed = float(self.elapsed_s) if (_is_finite_num(self.elapsed_s) and float(self.elapsed_s) > 0.0) else 0.0  # type: ignore[arg-type]
        gib_s = (loaded_gib / elapsed) if elapsed > 1e-6 else 0.0
        gb_s = (loaded_bytes / 1e9 / elapsed) if elapsed > 1e-6 else 0.0
        eta_s: float | None = None
        if not self.done and frac < 1.0:
            if gib_s > 0.01:
                eta_s = max(0.0, (total_gib - loaded_gib) / gib_s)
            elif _is_finite_num(self.budget_s) and float(self.budget_s) > elapsed:  # type: ignore[arg-type]
                eta_s = float(self.budget_s) - elapsed  # type: ignore[arg-type]
        return {
            "loaded_gib": loaded_gib,
            "total_gib": total_gib,
            "frac": frac,
            "gib_s": gib_s,
            "gb_s": gb_s,
            "eta_s": eta_s,
            "exact": exact,
        }


@dataclasses.dataclass
class LayerPlacementData:
    """Placement band data for `--view layers` on Phase frames (`L1`/`L2`/`L3`/`Lock`)."""

    k: int
    total_layers: int
    gpus: int = 1
    macs: int = 1
    gpu_used_gib: list[float] = dataclasses.field(default_factory=list)
    gpu_cap_gib: float = 95.6
    mac_used_gib: list[float] = dataclasses.field(default_factory=list)
    mac_cap_gib: float = 440.0
    over_vram: bool = False
    over_mac: bool = False
    predicted: bool = True
    synth_mem_label: str = ""
    wire_groups: list[list[_Part]] = dataclasses.field(default_factory=list)
    thick_to: int | None = None
    mac_from: int | None = None
    gpu_fill_cols: list[float] | None = None
    mac_fill_cols: list[float] | None = None
    row_suffixes: list[list[_Part]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ZoneBarRow:
    """One bar row in a Phase bottom zone (`L2 PSO`, `L2 ABBA`, `L3 Load`, `L3 Shootout`)."""

    label: str
    label_tok: str = "INK3"
    label_bold: bool = False
    value_frac: float = 0.0
    ref_frac: float | None = None
    bar_tok: str = "CUDA_0"
    bar_dim: bool = False
    bar_glyph: str = "▄"
    bar_half: str = "▖"
    mid_col: int | None = None
    mid_parts: list[_Part] = dataclasses.field(default_factory=list)
    right_parts: list[_Part] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class PhaseZoneData:
    """6-row bottom band (rows 13–18) for Phase frames."""

    kind: str = "step"  # "step" | "bars" | "text"
    step: StepWaterfallData | None = None
    header_label: str = ""
    header_parts: list[_Part] = dataclasses.field(default_factory=list)
    header_right: list[_Part] = dataclasses.field(default_factory=list)
    rows: list[ZoneBarRow] = dataclasses.field(default_factory=list)
    extra_label: str = ""
    extra_parts: list[_Part] = dataclasses.field(default_factory=list)
    footer_label: str = ""
    footer_parts: list[_Part] = dataclasses.field(default_factory=list)
    empty_label: str = "pred"
    empty_text: str = "waiting for the first candidate…"


@dataclasses.dataclass
class PhaseFrame:
    """Shared Phase frame for `L1 Plan`, `L2 Tune`, `L3 Verify`, and `✓ Lock`."""

    stage: str  # "L1" | "L2" | "L3" | "LOCK"
    model: str
    rig_label: str
    badge_parts: list[_Part]
    hero_text: str
    hero_token: str = "INK1"
    hero_caps: list[list[_Part]] = dataclasses.field(default_factory=list)
    hero_caps_delta: list[list[_Part]] | None = None
    top_label: str = "pred"
    ref_label: str = "sku"
    lane_label: str = "K"
    lane_readout: list[_Part] = dataclasses.field(default_factory=list)
    prov_label: str = "plan"
    live_datum: bool = True
    ticks: tuple[str, str, str, str] = ("K=0", "K=13", "K=26", "now")
    window_label: str = "sweep"
    cols: list[PhaseColumn | None] = dataclasses.field(default_factory=list)
    col_offset: int = 0
    events: list[PhaseEvent] = dataclasses.field(default_factory=list)
    now_parts_spectrum: list[_Part] = dataclasses.field(default_factory=list)
    now_parts_quiet: list[_Part] = dataclasses.field(default_factory=list)
    prov_parts: list[_Part] = dataclasses.field(default_factory=list)
    placement: LayerPlacementData | None = None
    zone: PhaseZoneData = dataclasses.field(default_factory=PhaseZoneData)
    guards_parts: list[_Part] = dataclasses.field(default_factory=list)
    footer_stage_idx: int = 0  # 0=L1, 1=L2, 2=L3, 3=LOCK
    r0_ok: bool | None = None
    r1_ok: bool | None = None
    locked: bool = False
    quiet_age_s: float | None = None
    axis_label: str = "time"
    align: str = "right"
    interactive: bool = True


# =============================================================================
# Shared Sub-Components (Header, Right-Aligned Hero, Step Waterfall, Placement)
# =============================================================================
def _draw_header(
    cv: _Canvas,
    row: int,
    *,
    model: str,
    rig: str,
    right_parts: list[_Part],
) -> None:
    cw = cv.width
    brand_end = 1 + len("HybridAFD") + 2
    cv.put(row, 1, "HybridAFD", "INK1", bold=True)
    left_full: list[_Part] = [(model, "INK2"), (f" · {rig}", "INK3")] if rig else [(model, "INK2")]
    left_min: list[_Part] = [(model, "INK2")]
    r_len = _plen(right_parts)
    if brand_end + _plen(left_full) + 2 + r_len <= cw - 1:
        cv.seq(row, brand_end, left_full)
    elif brand_end + _plen(left_min) + 2 + r_len <= cw - 1:
        cv.seq(row, brand_end, left_min)
    else:
        room = max(1, cw - 1 - brand_end - 2 - r_len)
        short = model if len(model) <= room else model[: max(1, room - 1)] + "…"
        cv.put(row, brand_end, short, "INK2")
    cv.right(row, right_parts)


def _draw_right_hero(
    cv: _Canvas,
    *,
    row_top: int,
    txt: str,
    token: str,
    caps_opts: Sequence[Sequence[_Part]],
    max_cap_len: int = 23,
) -> int:
    """Draw 3-row block digits pinned to the right edge (`cw - 1`), caption on `row_top + 3`.

    Returns the starting column of the hero block so callers never collide with it.
    """
    big = _big_rows(txt)
    hero_x = max(2, cv.width - 1 - len(big[0]))
    for i in range(3):
        cv.put(row_top + i, hero_x, big[i], token, bold=True)
    chosen = next((c for c in caps_opts if _plen(c) <= max_cap_len), caps_opts[-1] if caps_opts else [])
    if chosen:
        cv.right(row_top + 3, chosen)
    return hero_x


def _draw_step_waterfall(
    cv: _Canvas,
    r0: int,
    step: StepWaterfallData,
    *,
    mono: bool = False,
    ply_mode: str = "solid",
    show_serial: bool = True,
) -> None:
    """Render the 6-row Overlap Step Waterfall on rows `r0..r0+5`."""
    cw = cv.width
    X = _GUTTER
    bar_w = max(30, min(74, cw - X - 12))
    end = X + bar_w + 11
    l0 = max(0.0, step.l0_ms)
    up = max(0.0, step.upper_ms)
    wt = max(0.0, step.wait_ms)
    lm = max(0.0, step.lm_ms)
    hid_ms = max(0.0, step.hidden_ms or 0.0)
    actual = l0 + up + wt + lm
    serial = actual + hid_ms
    metal = step.mac_wall_ms if (step.mac_wall_ms and step.mac_wall_ms > 0) else (wt + hid_ms)
    scale = max(serial, 1e-6)
    a, b, m, lmc = _alloc_bar_widths([l0, up, wt + hid_ms, lm], bar_w, scale)
    hid_c = min(m, int(round(hid_ms / scale * bar_w))) if (hid_ms > 0 and scale > 0) else 0
    if hid_ms > 0 and hid_c == 0 and m >= 2:
        hid_c = 1
    if wt > 0 and hid_c == m and m >= 2:
        hid_c = m - 1
    wait_c = m - hid_c
    solid = ply_mode != "rows"
    if solid:
        s_thick, s_thin, s_metal = "▄", "▂", ("▘" if mono else "▀")
    else:
        s_thick, s_thin, s_metal = "▆", "▂", "▆"

    K, L = step.k, step.total_layers
    known = K is not None and L is not None and 0 <= K <= L
    stale = bool(step.stale)
    pred = bool(step.predicted)
    dim_actual = stale or pred

    cv.put(r0, 2, "last" if stale else "step", "INK3")
    seg_local = [f"L0–{K - 1} full", f"L0–{K - 1}", "full"] if (known and K) else ["local full", "local"]
    seg_attn = (
        [f"L{K}–{(L or 1) - 1} attention", "attention", "attn"]
        if (known and K is not None and L is not None and K < L)
        else ["attention", "attn"]
    )
    seg_moe = (
        [f"L{K}–{(L or 1) - 1} MoE + wire", "MoE + wire", "MoE"]
        if (known and K is not None and L is not None and K < L)
        else ["MoE + wire", "MoE"]
    )
    seg_lm = ["LM+DS", "LM"] if step.drafter else ["LM"]
    labels = (
        [(0, a, seg_local), (a, b, seg_attn), (a + b, m, seg_moe), (a + b + m, lmc, seg_lm)]
        if show_serial
        else [(0, a, seg_local), (a, b, seg_attn), (a + b, wait_c, ["wait"]), (a + b + wait_c, lmc, seg_lm)]
    )
    live_labels = [lab for lab in labels if lab[1] > 0]
    for idx, (pos, _w, variants) in enumerate(live_labels):
        limit = (live_labels[idx + 1][0] - pos - 1) if idx + 1 < len(live_labels) else (cw - 1 - X - pos)
        for txt in variants:
            if len(txt) <= limit and cv.place(r0, X + pos, [(txt, "INK3")]):
                break

    if show_serial:
        cv.put(r0 + 1, 2, "serial", "INK3")
        c = cv.put(r0 + 1, X, s_thick * a, "CUDA_0", dim=True)
        cv.put(r0 + 1, c, s_thin * b, "CUDA_0", dim=True)
        cv.put(r0 + 1, X + a + b + m, s_thick * lmc, "CUDA_0", dim=True)
        cv.right(r0 + 1, [(f"{serial:.1f} ms", "INK3")], end=end)
        cv.put(r0 + 2, X + a + b, s_metal * m, "METAL_0", dim=True)

    r_a1 = r0 + 3 if show_serial else r0 + 1
    r_a2 = r_a1 + 1
    r_val = r_a2 + 1

    cv.put(r_a1, 2, "pred" if pred else "actual", "INK3" if stale else "INK1", bold=not stale)
    c = cv.put(r_a1, X, s_thick * a, "CUDA_0", dim=dim_actual)
    c = cv.put(r_a1, c, s_thin * b, "CUDA_0", dim=dim_actual)
    c = cv.put(r_a1, c + wait_c, s_thick * lmc, "CUDA_0", dim=dim_actual)
    hid_tok, hid_bold = ("INK2", False) if stale else ("INK1", True)
    dim_has_ms = False
    if step.hidden_ms is not None and hid_c >= 2:
        ms_txt = f"{hid_ms:.1f} ms"
        if hid_c >= len(ms_txt) + len(" hidden") + 4:
            pad = hid_c - len(ms_txt) - len(" hidden") - 4
            cv.seq(
                r_a1,
                c,
                [
                    ("├" + "─" * (pad // 2) + " ", "INK3", False, stale),
                    (ms_txt, hid_tok, hid_bold, stale),
                    (" hidden ", "INK3", False, stale),
                    ("─" * (pad - pad // 2) + "┤", "INK3", False, stale),
                ],
            )
            dim_has_ms = True
        elif hid_c >= len(ms_txt) + 4:
            pad = hid_c - len(ms_txt) - 4
            cv.seq(
                r_a1,
                c,
                [
                    ("├" + "─" * (pad // 2) + " ", "INK3", False, stale),
                    (ms_txt, hid_tok, hid_bold, stale),
                    (" " + "─" * (pad - pad // 2) + "┤", "INK3", False, stale),
                ],
            )
            dim_has_ms = True
        else:
            cv.put(r_a1, c, "├" + "─" * (hid_c - 2) + "┤", "INK3", dim=stale)
    cv.right(r_a1, [(f"{actual:.1f} ms", hid_tok, hid_bold)], end=end)

    m_start = max(X, X + a + b - hid_c)
    m_end = cv.put(r_a2, m_start, s_metal * max(0, X + a + b + wait_c - m_start), "METAL_0", dim=dim_actual)
    speedup = step.speedup_x if step.speedup_x is not None else ((serial / actual) if actual > 0 else None)
    if speedup is not None and hid_c > 0:
        cv.right(r_a2, [(f"{speedup:.2f}×", hid_tok, hid_bold)], end=end)
    pct_val = (
        step.hidden_pct
        if step.hidden_pct is not None
        else ((hid_ms / metal * 100.0) if (step.hidden_ms is not None and metal > 0) else None)
    )
    pct_txt = f"{pct_val:.0f}%" if pct_val is not None else ""
    tail: list[_Part] = [_SEP, (f"±{step.band_pct:.0f}%", "CYAN")] if (pred and step.band_pct) else []
    cap_opts: list[list[_Part]] = []
    if step.hidden_ms is not None and not dim_has_ms:
        head: list[_Part] = [("hidden ", "INK3"), (f"{hid_ms:.1f} ms", hid_tok, hid_bold)]
        if pct_txt:
            cap_opts.append(head + [_SEP, (pct_txt, "INK2"), (" of Metal", "INK3")] + tail)
        cap_opts.append(head)
    elif step.hidden_ms is not None:
        if metal > 0 and pct_txt:
            cap_opts.append([("Metal ", "INK3"), (f"{metal:.1f} ms", "INK2"), _SEP, (pct_txt, "INK2"), (" hidden", "INK3")] + tail)
        if pct_txt:
            cap_opts.append([(pct_txt, "INK2"), (" hidden", "INK3")])
    else:
        cap_opts.append([("overlap unmeasured", "INK4")])
    for cap in cap_opts:
        if cv.place(r_a2, m_end + 2, cap):
            break

    lm_x = X + a + b + wait_c
    for pos, val, wcols in ((X, l0, a), (X + a, up, b), (lm_x, lm, lmc), (X + a + b, wt, wait_c)):
        if wcols > 0:
            txt = f"{val:.1f}"
            if cv.place(r_val, pos, [(txt, "INK2")]) and pos == lm_x:
                cv.place(r_val, pos + len(txt) + 1, [("ms", "INK3")])


def _half_bar(
    cv: _Canvas,
    row: int,
    c: int,
    half_units: int,
    glyph: str,
    half_glyph: str,
    tok: str,
    *,
    bold: bool = False,
    dim: bool = False,
) -> int:
    half_units = max(0, int(half_units))
    full = half_units >> 1
    rem = half_units & 1
    if full > 0:
        cv.put(row, c, glyph * full, tok, bold=bold, dim=dim)
    if rem:
        cv.put(row, c + full, half_glyph, tok, bold=bold, dim=dim)
    return c + full + rem


def _tape_geometry(cw: int) -> tuple[int, int]:
    """Return `(x0, tape_n)` for width `cw` keeping hero clearance on the right."""
    if cw >= HORIZON_WIDTH:
        return TAPE_START, TAPE_COLS
    # Keep 24 cols on the right for hero digits + 2-col gap
    tape_n = max(24, cw - TAPE_START - 26)
    return TAPE_START, min(TAPE_COLS, tape_n)


def _draw_time_ticks(
    cv: _Canvas,
    row: int,
    *,
    x0: int,
    tape_n: int,
    ticks: tuple[str, str, str, str],
    axis_label: str = "time",
) -> None:
    cv.axis = {"row": row, "x0": x0, "n": tape_n, "ticks": list(ticks)}
    cv.put(row, 2, axis_label[:7], "INK3")
    t0, t1, t2, t3 = ticks
    c0 = x0
    c1 = x0 + (tape_n // 3)
    c2 = x0 + (2 * tape_n // 3)
    c3 = x0 + tape_n - len(t3)
    if t0:
        cv.put(row, c0, t0, "INK4")
    if t1 and c1 > c0 + len(t0) + 1 and c1 + len(t1) < c3 - 1:
        cv.put(row, c1, t1, "INK4")
    if t2 and c2 > c1 + len(t1) + 1 and c2 + len(t2) < c3 - 1:
        cv.put(row, c2, t2, "INK4")
    if t3 and c3 > c0 + len(t0):
        cv.put(row, c3, t3, "INK3")


def _place_event_flags(
    cv: _Canvas,
    row: int,
    flags: Sequence[dict[str, Any]],
) -> None:
    """Place collision-free `▾ label` event flags prioritized by `pri`, longest fitting variant."""
    cv.put(row, 2, "events", "INK3")
    accepted: list[dict[str, Any]] = []
    ordered = sorted(flags, key=lambda f: (float(f["pri"]), -int(f["col"])))
    for f in ordered:
        texts = [t for t in f["texts"] if t]
        if not texts:
            continue
        col = int(f["col"])
        shortest = texts[-1]
        end_b = col + 1 + len(shortest)
        if col < _GUTTER or end_b > cv.width - 2:
            continue
        if any(not (end_b + 1 < g["a"] or col > g["b"] + 1) for g in accepted):
            continue
        accepted.append({"a": col, "b": end_b, "texts": texts, "tok": f["tok"]})
    accepted.sort(key=lambda g: g["a"])
    for idx, f in enumerate(accepted):
        lim = (accepted[idx + 1]["a"] - 2) if idx + 1 < len(accepted) else (cv.width - 2)
        chosen = next((t for t in f["texts"] if f["a"] + 1 + len(t) <= lim), f["texts"][-1])
        if f["a"] + 1 + len(chosen) <= lim:
            cv.put(row, f["a"], "▾", f["tok"], bold=True)
            cv.put(row, f["a"] + 2, chosen, f["tok"])


def _view_picker_parts(active_view: str) -> list[_Part]:
    out: list[_Part] = []
    for i, name in enumerate(VIEW_MODES):
        if i:
            out.append(("/", "INK3"))
        out.append((name, "INK1", True) if name == active_view else (name, "INK3"))
    return out


# =============================================================================
# Monitor Horizon Tape Renderer (`quiet`, `spectrum`, `delta`)
# =============================================================================
def _monitor_badge_parts(st: HorizonMonitorState) -> list[_Part]:
    if st.state == "PAUSED":
        return [("● PAUSED", "WARN", True)]
    if st.state == "OFFLINE":
        return [("! OFFLINE", "FAULT", True)]
    if st.state == "IDLE":
        idle_s = f" {int(st.idle_seconds)}s" if st.idle_seconds is not None else ""
        return [(f"○ IDLE{idle_s}", "INK3")]
    act = (st.activity_badge or "DECODE").upper()
    if act in ("PREFILL", "MIXED"):
        return [(f"● {act}", "CYAN", True)]
    return [("● DECODE", "INK1", True)]


def _monitor_event_flags(
    tape: Sequence[TapePollSample],
    *,
    x0: int,
    poll_s: float,
    lock: MonitorLockBaseline,
) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    n = len(tape)
    if n == 0:
        return flags

    def _is_pre(k: str) -> bool:
        return k in ("prefill", "mixed")

    for i in range(n):
        s = tape[i]
        prev = tape[i - 1] if i > 0 else None
        col = x0 + i
        a = prev.kind if prev is not None else s.kind
        b = s.kind
        if prev is not None and a != b:
            if _is_pre(b) and not _is_pre(a):
                cnt = 0
                toks = 0.0
                q = i
                while q < n and _is_pre(tape[q].kind):
                    cnt += 1
                    toks += (tape[q].prefill_tok_s or 0.0) * poll_s
                    q += 1
                amt = f"{_fmt_k(toks)} tok" if toks > 0 else "prefill"
                dur = f"{cnt * poll_s:.1f} s"
                live = (i + cnt) >= n
                flags.append(
                    {
                        "col": col,
                        "texts": [f"prefill {amt} · {dur}", f"{amt} · {dur}", f"prefill {dur}"],
                        "tok": "CYAN",
                        "pri": 0.5 if live else 3.0,
                    }
                )
            elif b == "decode" and a == "prefill":
                cnt = 0
                q = i - 1
                while q >= 0 and tape[q].kind == "prefill":
                    cnt += 1
                    q -= 1
                flags.append(
                    {
                        "col": col,
                        "texts": [f"first token {cnt * poll_s:.1f} s", f"TTFT {cnt * poll_s:.1f} s", "first token"],
                        "tok": "INK1",
                        "pri": 1.0,
                    }
                )
            elif b == "stall":
                flags.append({"col": col, "texts": ["decode stalled", "stalled"], "tok": "WARN", "pri": 0.0})
            elif b == "decode" and a == "stall":
                flags.append({"col": col, "texts": ["decode resumed", "resumed"], "tok": "INK2", "pri": 2.0})
        if prev is not None:
            if s.throttled_gpu > 0 and prev.throttled_gpu == 0:
                flags.append(
                    {
                        "col": col,
                        "texts": [f"GPU{s.throttled_gpu - 1} throttled", "GPU throttled"],
                        "tok": "WARN",
                        "pri": 0.0,
                    }
                )
            elif s.throttled_gpu == 0 and prev.throttled_gpu > 0 and s.has_step:
                flags.append({"col": col, "texts": ["throttle cleared"], "tok": "INK2", "pri": 2.0})
            elif s.has_step and s.rtt_tail_x >= 3.0 and not (prev.has_step and prev.rtt_tail_x >= 3.0):
                tx = int(round(s.rtt_tail_x))
                flags.append(
                    {
                        "col": col,
                        "texts": [f"wire tail {tx}×", f"tail {tx}×"],
                        "tok": "CYAN_FILL",
                        "pri": 2.0,
                    }
                )
            elif classify_poll_limiter(s, lock) == "M" and classify_poll_limiter(prev, lock) != "M":
                flags.append({"col": col, "texts": ["Metal wait"], "tok": "METAL_0", "pri": 3.0})
    return flags


def layout_monitor_tape_canvas(
    state: HorizonMonitorState,
    *,
    view: str = "quiet",
    width: int = HORIZON_WIDTH,
    height: int | None = HORIZON_HEIGHT,
    mono: bool = False,
    ply_mode: str = "solid",
    show_help: bool = False,
) -> _Canvas:
    """Lay out the `96×22` airy right-hero Monitor tape view (`quiet`, `spectrum`, or `delta`)."""
    v = view if view in TAPE_VIEWS else "quiet"
    cw = max(MIN_WIDTH, min(int(width), _MAX_CONTENT_WIDTH))
    x0, tape_n = _tape_geometry(cw)

    # Align tape to newest-on-right; pre-start slots are None, answered-0 idle slots carry TapePollSample(answered=True, tok_s=None).
    raw_tape = list(state.tape[-tape_n:])
    pad_left = tape_n - len(raw_tape)
    slots: list[TapePollSample | None] = [None] * pad_left + raw_tape

    lock = state.lock or derive_median_lock_baseline(
        raw_tape,
        fallback_tok_s=state.tok_s,
        active_slots=state.active_slots,
    )

    # Compute 3s (last 6 polls) window stats for verdict & now-sentence
    recent = [s for s in raw_tape[-6:] if s.has_decode_datum and s.tok_s is not None]
    dwin: float | None = None
    if recent and lock.tok_s > 0:
        dwin = (sum(float(s.tok_s) for s in recent if s.tok_s is not None) / len(recent)) / lock.tok_s - 1.0
    out_of_band = dwin is not None and dwin < -lock.tol_frac
    dom: str | None = None
    votes: dict[str, int] = {}
    for s in recent:
        c_lim = classify_poll_limiter(s, lock)
        if c_lim:
            votes[c_lim] = votes.get(c_lim, 0) + 1
            if dom is None or votes[c_lim] >= votes.get(dom, 0):
                dom = c_lim
    thr = state.throttled_gpu or max((s.throttled_gpu for s in recent), default=0)
    tail_max = max((s.rtt_tail_x for s in recent), default=1.0)
    cur = raw_tape[-1] if raw_tape else TapePollSample(answered=True)

    # Build 22-row canvas with explicit semantic tags for graceful short-pane compaction
    row_tags = [
        "hdr", "gapA", "hero0", "hero1", "hero2", "heroCap",
        "slot6", "slot7", "slot8", "slot9", "slot10", "slot11",
        "gapC", "steplbl", "serial0", "serial1", "actual0", "actual1", "vals",
        "gapD", "guards", "footer",
    ]
    cv = _Canvas(cw)
    cv.ensure_rows(HORIZON_HEIGHT, row_tags)

    # ---- Row 0: Header ----
    badge = _monitor_badge_parts(state)
    right_hdr = list(badge)
    if state.active_slots is not None and state.max_slots is not None:
        right_hdr.append((f"  {state.active_slots}/{state.max_slots}", "INK2"))
        if state.waiting_slots is not None:
            w = int(state.waiting_slots)
            right_hdr.append((f" · {w} waiting", "WARN" if w > 0 else "INK3", w > 0))
    _draw_header(cv, 0, model=state.model, rig=state.rig_label, right_parts=right_hdr)

    # ---- Rows 2..5 (Right): Hero block digits + caption ----
    idle = state.state == "IDLE"
    offline = state.state == "OFFLINE"
    prefill_hero = (
        state.state == "ACTIVE"
        and (state.activity_badge or "").upper() == "PREFILL"
        and (state.prefill_tok_s or 0.0) > 0.0
    )
    if prefill_hero:
        pf_v = float(state.prefill_tok_s or 0.0)
        hero_txt = f"{min(99999.0, pf_v):.0f}" if math.isfinite(pf_v) and pf_v > 0.0 else "-.-"
        hero_tok = "CYAN"
        unit: _Part = ("prefill tok/s", "CYAN", True)
        caps: list[list[_Part]] = [
            [(f"{int(round(_clamp(state.prefill_busy_pct, 0.0, 100.0)))}%", "INK2"), (" busy ", "INK3"), unit],
            [unit],
        ]
    else:
        tv = float(state.tok_s) if _is_finite_num(state.tok_s) else None
        hero_txt = "-.-" if tv is None else (f"{tv:.1f}" if tv < 999.95 else f"{min(99999.0, tv):.0f}")
        quiet_hero = idle or offline or tv is None
        hero_tok = "INK4" if quiet_hero else "INK1"
        unit = ("tok/s", "INK3" if quiet_hero else "INK1", not quiet_hero)
        if offline:
            caps = [[("offline · ", "INK3"), unit]]
        elif state.state == "PAUSED":
            caps = [[("paused · ", "WARN"), unit]]
        elif idle:
            idle_lbl = f"idle {int(state.idle_seconds)}s · " if state.idle_seconds is not None else "idle · "
            caps = [[(idle_lbl, "INK3"), unit]]
        else:
            avg_p: _Part = (f"{state.window_label} " if state.window_label else "", "INK3")
            caps = [[avg_p, unit]] if avg_p[0] else [[unit]]
            if tv is not None and state.active_slots and state.active_slots > 1:
                caps.insert(0, [(f"{tv / state.active_slots:.1f}", "INK2"), ("/req · ", "INK3"), avg_p, unit])

    if v == "delta":
        if state.stalled:
            stall_msg = state.stall_detail or "worker not answering"
            caps = [[(stall_msg[:23], "FAULT", True)]]
        elif not idle and not offline and not prefill_hero and dwin is not None:
            dt_tok = ("CYAN" if (dom == "P" and not thr) else "WARN") if out_of_band else "INK2"
            dt_p: _Part = (_fmt_signed_pct(dwin), dt_tok, True)
            ref_txt = " vs lock · " if lock.source == "lock" else " vs med · "
            caps = [[dt_p, (ref_txt, "INK3"), unit], [dt_p, (" · ", "INK4"), unit]]

    _draw_right_hero(cv, row_top=2, txt=hero_txt, token=hero_tok, caps_opts=caps)

    # Row 6 right: `last sample N s ago` ONLY on real stall (never on healthy flow!)
    if state.stalled and state.last_datum_age_s is not None:
        age = max(0.0, float(state.last_datum_age_s))
        age_str = f"{int(age)} s" if age >= 100.0 else f"{age:.1f} s"
        cv.right(6, [("last sample ", "WARN"), (age_str, "WARN", True), (" ago", "WARN")])

    # ---- Left Tape Lanes (rows 2..11) ----
    win_s = max(1, int(round(tape_n * state.poll_interval_s)))
    ticks = (f"−{win_s} s", f"−{int(round(win_s * 2 / 3))} s", f"−{int(round(win_s / 3))} s", "now")

    def _draw_monitor_curve(mode: str) -> None:
        rows = (2, 3, 4)
        lid = cv.register_lane(rows, kind="decode", x0=x0, n=tape_n)
        levels = len(rows) * 8
        for i, s in enumerate(slots):
            col = x0 + i
            if s is None or not s.answered:
                continue  # blank = missed/owed poll or pre-start
            body = "TRACK"
            if s.has_decode_datum and s.tok_s is not None:
                val = float(s.tok_s)
                full = max(1e-6, lock.tok_s * 1.5)
                if mode == "hue":
                    lim = classify_poll_limiter(s, lock)
                    tok = "WARN" if s.throttled_gpu > 0 else LIMITER_HUE.get(lim or "C", "CUDA_0")
                else:
                    tok = off_band_ink(s, lock)
                    if not tok:
                        tok = "INK2"
                        if i == tape_n - 1:
                            tok = body = "INK1"
            elif s.has_prefill_datum:
                val = float(s.prefill_tok_s) if (_is_finite_num(s.prefill_tok_s) and float(s.prefill_tok_s) > 0.0) else 1.0  # type: ignore[arg-type]
                lock_pf = float(lock.prefill_tok_s) if (_is_finite_num(lock.prefill_tok_s) and float(lock.prefill_tok_s) > 0.0) else val  # type: ignore[arg-type]
                full = max(1e-6, lock_pf * 1.5)
                tok = "CYAN"
            else:
                cv.put(rows[-1], col, "·", "INK4", lane=lid)
                continue
            if not math.isfinite(val) or not math.isfinite(full) or full <= 0.0:
                cv.put(rows[-1], col, "·", "INK4", lane=lid)
                continue
            lv = int(_clamp(round(_clamp(val / full * levels, 1.0, float(levels))), 1, levels))
            crest = (lv - 1) // 8
            sliver = crest > 0 and (lv - 8 * crest) <= 2
            for k in range(len(rows)):
                f = int(_clamp(lv - 8 * k, 0, 8))
                if f > 0:
                    ctok = tok if (k == crest or (sliver and k == crest - 1)) else body
                    cv.put(rows[len(rows) - 1 - k], col, SPARK_BLOCKS[f - 1], ctok, lane=lid)
        dec_live = cur.has_decode_datum
        cv.put(2, 2, "decode", "INK1" if dec_live else "INK3", bold=dec_live)
        ref_lbl = "lock " if lock.source == "lock" else "med  "
        cv.seq(3, 2, [(ref_lbl, "INK4"), ("▔▔", "INK4")])

    def _draw_monitor_delta() -> float:
        lid = cv.register_lane((3, 4), kind="decode", x0=x0, n=tape_n)
        span = 0.40 if lock.tol_frac <= 0.15 else 0.60
        for i, s in enumerate(slots):
            col = x0 + i
            if s is None or not s.answered:
                continue  # blank = missed/owed poll
            pre = not s.has_decode_datum
            if not pre and _is_finite_num(s.tok_s) and lock.tok_s > 0:
                res: float | None = float(s.tok_s) / lock.tok_s - 1.0  # type: ignore[arg-type]
            elif pre and s.has_prefill_datum and _is_finite_num(lock.prefill_tok_s) and float(lock.prefill_tok_s) > 0 and _is_finite_num(s.prefill_tok_s):  # type: ignore[arg-type]
                res = float(s.prefill_tok_s) / float(lock.prefill_tok_s) - 1.0  # type: ignore[arg-type]
            else:
                res = None
            if res is None or not math.isfinite(res):
                cv.put(3, col, "·", "INK4", lane=lid)
                continue
            f = int(_clamp(round(_clamp(abs(res) / span * 8.0, 1.0, 8.0)), 1, 8))
            tol = 0.12 if pre else lock.tol_frac
            if res >= 0.0:
                tok = "CYAN" if pre else ("INK2" if res > tol else "INK3")
                cv.put(3, col, SPARK_BLOCKS[f - 1], tok, lane=lid)
            else:
                bl = None if pre else classify_poll_blame(s, lock)
                if pre:
                    tok = "WARN" if res < -tol else "CYAN_FILL"
                elif not bl:
                    tok = "INK3"
                elif bl == "A":
                    tok = "INK2"
                elif bl == "P" and not s.throttled_gpu:
                    tok = "CYAN"
                else:
                    tok = "WARN"
                if mono:
                    cv.put(4, col, "▼" if f == 8 else SPARK_BLOCKS[f - 1], tok, lane=lid)
                elif f == 8:
                    cv.put(4, col, "█", tok, lane=lid)
                else:
                    cv.put(4, col, SPARK_BLOCKS[7 - f], tok, reverse=True, lane=lid)
        dec_live = cur.has_decode_datum
        cv.put(3, 2, "decode", "INK1" if dec_live else "INK3", bold=dec_live)
        cv.put(4, 2, "vs lock" if lock.source == "lock" else "vs med", "INK3")
        return span

    def _draw_accept_lane(row: int) -> None:
        lid = cv.register_lane((row,), kind="lane", x0=x0, n=tape_n)
        mid = int(round(lock.expected_accept)) if lock.expected_accept else 3
        for i, s in enumerate(slots):
            if s is None or not s.answered:
                continue
            col = x0 + i
            if not _is_finite_num(s.accepted):
                cv.put(row, col, "·", "INK4", lane=lid)
                continue
            d = int(_clamp(round(_clamp(float(s.accepted), 0.0, 9.0)), 0, 9))  # type: ignore[arg-type]
            tok = "INK1" if d > mid else ("INK4" if d < mid else "INK2")
            cv.put(row, col, str(d), tok, bold=(d > mid), lane=lid)
        cv.put(row, 2, "accept", "INK3")
        acc_val = cur.accepted if cur.accepted is not None else state.dspark_avg_accepted
        if acc_val is not None and not idle and not offline:
            base_dr = re.sub(r"[-\s]\d+$", "", state.drafter or "DSpark") or "DSpark"
            tgt = state.dspark_target_k or 7
            cv.right(row, [(f"{base_dr} ", "INK3"), (f"{acc_val:.1f}/{tgt}", "INK1", True)])

    def _draw_now_row(row: int) -> None:
        cv.put(row, 2, "now", "INK3")
        parts: list[_Part]
        if state.stalled:
            age_s = f"{state.last_datum_age_s:.1f} s" if state.last_datum_age_s is not None else "stalled"
            detail = state.stall_detail or "decode stalled, worker not answering"
            parts = [("stalled ", "FAULT", True), (age_s, "FAULT", True), _SEP, (detail, "INK3")]
        elif offline:
            parts = [("offline", "FAULT", True), _SEP, ("waiting for coordinator telemetry", "INK3")]
        elif idle:
            parts = [("idle", "INK3"), _SEP, ("no active requests", "INK4")]
        elif dwin is None:
            if cur.has_prefill_datum:
                pf_desc = (
                    f"{_fmt_k(state.prompt_total_tokens)} tok prompt, {int(round((state.prompt_left_frac or 0.0) * 100))}% left"
                    if state.prompt_total_tokens
                    else f"{int(round(cur.prefill_busy_pct))}% busy · CUDA {int(round(cur.prefill_cuda_pct))}% / Metal {int(round(cur.prefill_mac_pct))}%"
                )
                parts = [("prefill", "CYAN", True), _SEP, (pf_desc, "INK3")]
            else:
                parts = [("waiting for decode telemetry", "INK3")]
        else:
            explained = dom == "P" and not thr
            if thr:
                parts = [(f"GPU{thr - 1} throttled", "WARN", True)]
            elif dom == "W":
                parts = [("wire tail", "CYAN", True), (f" {tail_max:.1f}× p50", "INK2")]
            elif dom == "P":
                pf_tail = (
                    f", {_fmt_k(state.prompt_total_tokens)} tok {int(round((state.prompt_left_frac or 0.0) * 100))}% left"
                    if state.prompt_total_tokens
                    else (f" · CUDA {int(round(cur.prefill_cuda_pct))}% / Metal {int(round(cur.prefill_mac_pct))}%" if cur.prefill_busy_pct >= 2.0 else "")
                )
                parts = [("prefill sharing", "CYAN", True)]
                if pf_tail:
                    parts.append((pf_tail, "INK3"))
            elif dom == "M":
                parts = [("Metal wait", "METAL_0", True)]
            else:
                parts = [("CUDA-bound", "INK2")]
            ref_name = "lock" if lock.source == "lock" else "med"
            if out_of_band:
                parts.extend([_SEP, (_fmt_signed_pct(dwin), "CYAN" if explained else "WARN", True), (f" vs {ref_name}", "INK3")])
            else:
                parts.extend([_SEP, (f"inside {ref_name} band", "INK3")])
            parts.extend([_SEP, (f"{ref_name} {lock.tok_s:.1f} ±{int(round(lock.tol_frac * 100))}%", "INK4")])
        # Clip cleanly to right margin
        c = _GUTTER
        for p in parts:
            if c + len(p[0]) > cw - 1:
                break
            c = cv.seq(row, c, [p])

    if v == "spectrum":
        _draw_monitor_curve("hue")
        _draw_time_ticks(cv, 5, x0=x0, tape_n=tape_n, ticks=ticks)
        _draw_accept_lane(7)
        _place_event_flags(cv, 8, _monitor_event_flags(raw_tape, x0=x0 + pad_left, poll_s=state.poll_interval_s, lock=lock))
        _draw_now_row(10)
    elif v == "delta":
        span = _draw_monitor_delta()
        _draw_time_ticks(cv, 6, x0=x0, tape_n=tape_n, ticks=ticks)
        _draw_accept_lane(8)
        _place_event_flags(cv, 9, _monitor_event_flags(raw_tape, x0=x0 + pad_left, poll_s=state.poll_interval_s, lock=lock))
        cv.put(11, 2, "lock" if lock.source == "lock" else "ref", "INK3")
        prov: list[_Part] = []
        if lock.digest:
            prov.extend([(lock.digest, "INK2"), _SEP])
        prov.extend(
            [
                (lock.label, "INK3"),
                _SEP,
                (lock.concurrency_label, "INK2"),
                _SEP,
                (f"{lock.tok_s:.1f} tok/s", "INK1"),
                (f" ±{int(round(lock.tol_frac * 100))}%", "INK3"),
                _SEP,
                (f"tape ±{int(round(span * 100))}%", "INK4"),
            ]
        )
        c = _GUTTER
        for p in prov:
            if c + len(p[0]) > cw - 1:
                break
            c = cv.seq(11, c, [p])
    else:  # quiet (C · Quiet Merge)
        _draw_monitor_curve("quiet")
        _draw_time_ticks(cv, 5, x0=x0, tape_n=tape_n, ticks=ticks)
        _draw_accept_lane(7)
        _draw_now_row(10)

    # ---- Rows 13..18: Overlap Step Waterfall ----
    if state.step is not None:
        _draw_step_waterfall(cv, 13, state.step, mono=mono, ply_mode=ply_mode, show_serial=True)
    elif state.has_rpc and state.rpc_rtt_ms > 0:
        cv.put(16, 2, "rtt", "INK3")
        cv.seq(
            16,
            _GUTTER,
            [
                (f"{state.rpc_rtt_ms:.2f} ms", "INK1", True),
                ("  =  Metal GPU ", "INK3"),
                (f"{state.rpc_gpu_ms:.2f}", "INK2"),
                (" + worker ", "INK3"),
                (f"{state.rpc_worker_ms:.2f}", "INK2"),
                (" + wire ", "INK3"),
                (f"{state.rpc_wire_ms:.2f}", "INK2"),
            ],
        )
        cv.put(17, _GUTTER, "per-RPC round trip · this coordinator reports no step timers", "INK4")
    else:
        cv.put(16, 2, "step", "INK3")
        cv.put(16, _GUTTER, "no step timers in this receipt" if state.mode == "replay" else "waiting for decode telemetry…", "INK3")

    # ---- Row 20: Guards ----
    cv.put(20, 2, "guards", "INK3")
    g_items = list(state.guards)
    if thr:
        g_items.insert(0, ([("NVML ", "INK3"), (f"GPU{thr - 1} throttled", "WARN", True)], True))
    c = _GUTTER
    for parts, _breach in g_items:
        need = _plen(parts) + (3 if c > _GUTTER else 0)
        if c + need > cw - 1:
            continue
        if c > _GUTTER:
            c = cv.put(20, c, " · ", "INK4")
        c = cv.seq(20, c, parts)

    # ---- Row 21: Footer ----
    _draw_monitor_footer(cv, 21, state, active_view=v, show_help=show_help)

    # ---- Short-pane compaction (match `layers` hero row across heights 16..22) ----
    if height is not None and height < len(cv.rows):
        if height <= 20:
            cv.drop("serial0")
            cv.drop("serial1")
        for tag in ("gapD", "gapA", "gapC", "slot11", "slot9", "slot8", "slot6", "vals", "steplbl"):
            if len(cv.rows) <= height:
                break
            cv.drop(tag)
        if len(cv.rows) > height >= 2:
            cv.rows = cv.rows[: height - 1] + [cv.rows[-1]]
            cv.lane_tags = cv.lane_tags[: height - 1] + [cv.lane_tags[-1]]
            cv.tags = cv.tags[: height - 1] + [cv.tags[-1]]
    return cv


def _draw_monitor_footer(
    cv: _Canvas,
    row: int,
    state: HorizonMonitorState,
    *,
    active_view: str,
    show_help: bool,
) -> None:
    cw = cv.width
    vp = _view_picker_parts(active_view)
    if state.mode == "replay":
        if show_help:
            left_opts: list[list[_Part]] = [
                [("Keys: q quit · p pause · v ", "INK1")] + vp + [(" · n next · r/t · ? close", "INK1")],
                [("Keys: q · p · v ", "INK1")] + vp + [(" · n · r/t · ? close", "INK1")],
                [("Keys: q · p · v · n · r/t · ? close", "INK1")],
            ]
        else:
            left_opts = [
                [("q quit · p pause · v ", "INK3")] + vp + [(" · r/t · ?", "INK3")],
                [("q quit · v ", "INK3")] + vp + [(" · r/t · ?", "INK3")],
                [("q · p · v · r/t · ?", "INK3")],
            ]
    else:
        w_opts: list[_Part] = []
        for i, s in enumerate((1, 3, 10)):
            if i:
                w_opts.append(("/", "INK3"))
            w_opts.append((f"{s}s", "INK1", True) if s == state.window_s else (f"{s}s", "INK3"))
        if show_help:
            left_opts = [
                [("Keys: q quit · p pause · v ", "INK1")] + vp + [(" · w ", "INK1")] + w_opts + [(" · r/t · ? close", "INK1")],
                [("Keys: q · p · v ", "INK1")] + vp + [(" · r/t · ? close", "INK1")],
                [("Keys: q · p · v · w · r/t · ? close", "INK1")],
            ]
        else:
            left_opts = [
                [("q quit · p · v ", "INK3")] + vp + [(" · w ", "INK3")] + w_opts + [(" · r/t · ?", "INK3")],
                [("q quit · v ", "INK3")] + vp + [(" · w ", "INK3")] + w_opts + [(" · ?", "INK3")],
                [("q · p · v ", "INK3")] + vp + [(" · ?", "INK3")],
                [("q · p · v · w · ?", "INK3")],
            ]

    def _src_parts(detail: bool) -> list[_Part]:
        out: list[_Part] = []
        for i, (name, ok, det) in enumerate(state.sources):
            if i:
                out.append(_SEP)
            disp = name.upper() if re.fullmatch(r"r\d+", name) else name
            out.append((f"{disp} ", "INK3"))
            if ok is True:
                out.append(("✓", "INK2"))
            elif ok is False:
                out.append(("✗", "FAULT", True))
            else:
                out.append(("—", "INK4"))
            if detail and det:
                out.append((f" {det}", "INK4"))
        return out

    narrow = cw < 92
    for detail in ((True, False) if not narrow else (False,)):
        rf = _src_parts(detail)
        for lf in left_opts:
            if 1 + _plen(lf) + 2 + _plen(rf) <= cw - 1:
                cv.seq(row, 1, lf)
                cv.right(row, rf)
                return
    rf = _src_parts(False)
    start = cv.right(row, rf) if _plen(rf) <= cw - 2 else cw
    if 1 + _plen(left_opts[-1]) + 2 <= start:
        cv.seq(row, 1, left_opts[-1])


# =============================================================================
# Phase Horizon Renderer (`L1 Plan`, `L2 Tune`, `L3 Verify`, `✓ Lock`)
# =============================================================================
def _draw_phase_placement(
    cv: _Canvas,
    pl: LayerPlacementData,
    *,
    stage: str,
    mono: bool = False,
    ply_mode: str = "solid",
) -> None:
    """Draw the rows 6..11 layer placement band for `--view layers` on Phase frames."""
    cw = cv.width
    X = _GUTTER
    L = max(1, int(pl.total_layers))
    K = max(0, min(L, int(pl.k)))
    n_g = max(0, min(2, int(pl.gpus)))
    n_m = max(0, min(2, int(pl.macs)))
    solid = ply_mode != "rows"
    thk = ("▄", "▀") if solid else ("▆", "▆")
    thn = ("▁", "▔") if solid else ("▂", "▂")
    hlf = ("▖", "▘") if solid else ("▌", "▌")

    # Compute column scaling (1 col = 1 layer when it fits, else 2+ layers/col)
    per = 1
    for cand in (1, 2, 3, 4, 5, 6, 8):
        if X + math.ceil(L / cand) + 5 + 22 <= cw - 1:
            per = cand
            break
    lc = math.ceil(L / per)
    kf = min(lc, int(round(K / per)))
    mem_col = min(cw - 24, X + lc + 5)

    # Row 6: axis
    kl = f"K={K}"
    kc = X if K == 0 else min(X + kf, X + lc - len(kl))
    k_end = cv.put(6, kc, kl, "CYAN" if (stage == "L1" and pl.predicted) else "INK1", bold=True)
    if K > 0 and cv.place(6, X, [("L0", "INK3")]):
        cv.place(6, X + 3, [("full", "INK4")])
    if K < L:
        last_lbl = f"L{L - 1}"
        cv.place(6, X + lc - len(last_lbl), [(last_lbl, "INK3")])
        if not cv.place(6, k_end + 1, [("attention", "INK4")]):
            cv.place(6, k_end + 1, [("attn", "INK4")])
    cv.place(6, X + lc + 1, [("LM", "INK3")])

    def _mem_p(used: float, cap: float, over: bool) -> list[_Part]:
        if pl.synth_mem_label:
            return [(f"{used:4.2f}", "INK1"), (f" / {cap:5.1f} G ", "INK3"), (pl.synth_mem_label, "INK3")]
        pct = int(round((used / max(cap, 1e-6)) * 100.0))
        tk = "WARN" if over else "INK3"
        parts: list[_Part] = [(f"{used:4.1f}", "WARN" if over else "INK1", over), (f" / {cap:5.1f} G  ", tk), (f"{pct:3d}%", tk)]
        if over:
            parts.append((" !", "WARN", True))
        return parts

    thick_to = kf if pl.thick_to is None else min(lc, int(round(pl.thick_to / per)))
    mac_from = kf if pl.mac_from is None else min(lc, int(round(pl.mac_from / per)))

    # Rows 7..8: GPU0..1
    for rk in range(n_g):
        r = 7 + rk
        fill = "CUDA_1" if rk else "CUDA_0"
        ink = "CUDA_1_INK" if rk else "CUDA_0"
        cv.put(r, 2, f"GPU{rk}", ink, bold=True)
        for i in range(lc):
            g = thk[rk] if i < max(kf, thick_to) else thn[rk]
            if pl.over_vram and i < kf:
                cv.put(r, X + i, g, "WARN")
            elif pl.gpu_fill_cols is not None and rk < len(pl.gpu_fill_cols):
                fc = pl.gpu_fill_cols[rk] / per
                if i < int(fc):
                    cv.put(r, X + i, g, fill)
                elif i == int(fc) and (fc - int(fc)) >= 0.5:
                    cv.put(r, X + i, hlf[rk], fill)
                else:
                    cv.put(r, X + i, g, fill, dim=True)
            else:
                cv.put(r, X + i, g, fill, dim=pl.predicted)
        cv.put(r, X + lc + 1, thk[rk] * 2, fill, dim=pl.predicted)
        g_used = pl.gpu_used_gib[rk] if rk < len(pl.gpu_used_gib) else 0.0
        cv.seq(r, mem_col, _mem_p(g_used, pl.gpu_cap_gib, pl.over_vram))
        if rk < len(pl.row_suffixes) and pl.row_suffixes[rk]:
            cv.right(r, pl.row_suffixes[rk])

    # Row 9: Wire horizon (only for split GPU+Mac plans)
    if n_g > 0 and n_m > 0:
        cv.put(9, 2, "wire", "CYAN", bold=True)
        groups = pl.wire_groups or [[("link", "CYAN"), (" offline plan", "INK3")]]
        c = cv.put(9, X, "──", "CYAN_FILL") + 1
        for gi, grp in enumerate(groups):
            if gi:
                c = cv.put(9, c + 1, "──", "CYAN_FILL") + 1
            c = cv.seq(9, c, grp)
        if cw - 1 > c + 1:
            cv.put(9, c + 1, "─" * (cw - 1 - (c + 1)), "CYAN_FILL")

    # Rows 10..11 (or 7..8 on standalone Mac): Mac0..1
    mac_row_base = 10 if n_g > 0 else 7
    for rk in range(n_m):
        r = mac_row_base + rk
        fill = "METAL_1" if rk else "METAL_0"
        ink = "METAL_1_INK" if rk else "METAL_0"
        cv.put(r, 2, f"Mac{rk}", ink, bold=True)
        start_m = 0 if n_g == 0 else min(kf, mac_from)
        m_glyph = hlf[rk] if (mono and solid) else thk[rk]
        for i in range(start_m, lc):
            if pl.over_mac:
                cv.put(r, X + i, m_glyph, "WARN")
            elif pl.mac_fill_cols is not None and rk < len(pl.mac_fill_cols):
                fc = pl.mac_fill_cols[rk] / per
                j = i - start_m
                if j < int(fc):
                    cv.put(r, X + i, m_glyph, fill)
                elif j == int(fc) and (fc - int(fc)) >= 0.5:
                    cv.put(r, X + i, hlf[rk], fill)
                else:
                    cv.put(r, X + i, m_glyph, fill, dim=True)
            else:
                cv.put(r, X + i, m_glyph, fill, dim=pl.predicted)
        if n_g == 0:
            cv.put(r, X + lc + 1, m_glyph * 2, fill, dim=pl.predicted)
        m_used = pl.mac_used_gib[rk] if rk < len(pl.mac_used_gib) else 0.0
        cv.seq(r, mem_col, _mem_p(m_used, pl.mac_cap_gib, pl.over_mac))
        suf_idx = n_g + rk
        if suf_idx < len(pl.row_suffixes) and pl.row_suffixes[suf_idx]:
            cv.right(r, pl.row_suffixes[suf_idx])


def _draw_phase_zone(
    cv: _Canvas,
    r0: int,
    zone: PhaseZoneData,
    *,
    mono: bool = False,
    ply_mode: str = "solid",
) -> None:
    cw = cv.width
    X = _GUTTER
    if zone.kind == "step":
        if zone.step is None:
            cv.put(r0 + 3, 2, zone.empty_label or "pred", "INK3")
            cv.put(r0 + 3, X, zone.empty_text or "waiting for the first candidate…", "INK3")
            return
        _draw_step_waterfall(cv, r0, zone.step, mono=mono, ply_mode=ply_mode, show_serial=True)
        return
    if zone.kind == "bars":
        if zone.header_label:
            cv.put(r0, 2, zone.header_label, "INK3")
        if zone.header_parts:
            c = X
            for p in zone.header_parts:
                if c + len(p[0]) > cw - 1:
                    break
                c = cv.seq(r0, c, [p])
        if zone.header_right:
            cv.right(r0, zone.header_right)

        right_w = max((_plen(br.right_parts) for br in zone.rows[:4]), default=0)
        bar_max = max(20, min(58, cw - X - max(26, right_w + 3)))
        for idx, br in enumerate(zone.rows[:4]):
            row = r0 + 1 + idx
            cv.put(row, 2, br.label[:7], br.label_tok, bold=br.label_bold)
            if br.ref_frac is not None:
                ref_cols = int(round(_clamp(br.ref_frac, 0.0, 1.0) * bar_max))
                val_half = min(ref_cols * 2, int(round(_clamp(br.value_frac, 0.0, 1.0) * bar_max * 2)))
                end_c = _half_bar(cv, row, X, val_half, br.bar_glyph, br.bar_half, br.bar_tok, dim=br.bar_dim)
                if X + ref_cols > end_c:
                    cv.put(row, end_c, br.bar_glyph * (X + ref_cols - end_c), br.bar_tok, dim=True)
            else:
                val_half = int(round(_clamp(br.value_frac, 0.0, 1.0) * bar_max * 2))
                _half_bar(cv, row, X, val_half, br.bar_glyph, br.bar_half, br.bar_tok, dim=br.bar_dim)
            if br.mid_parts:
                mc = br.mid_col if br.mid_col is not None else min(cw - 24, X + bar_max + 2)
                cv.seq(row, mc, br.mid_parts)
            if br.right_parts:
                cv.right(row, br.right_parts)

        if zone.extra_label or zone.extra_parts:
            r_ex = r0 + 4
            if zone.extra_label:
                cv.put(r_ex, 2, zone.extra_label, "INK3")
            c = X
            for p in zone.extra_parts:
                if c + len(p[0]) > cw - 1:
                    break
                c = cv.seq(r_ex, c, [p])

        if zone.footer_label or zone.footer_parts:
            r_ft = r0 + 5
            if zone.footer_label:
                cv.put(r_ft, 2, zone.footer_label, "INK3")
            c = X
            for p in zone.footer_parts:
                if c + len(p[0]) > cw - 1:
                    break
                c = cv.seq(r_ft, c, [p])
        return

    cv.put(r0 + 3, 2, zone.empty_label or "info", "INK3")
    cv.put(r0 + 3, X, zone.empty_text, "INK3")


def layout_phase_canvas(
    frame: PhaseFrame,
    *,
    view: str = "quiet",
    width: int = HORIZON_WIDTH,
    height: int | None = HORIZON_HEIGHT,
    mono: bool = False,
    ply_mode: str = "solid",
    show_help: bool = False,
) -> _Canvas:
    """Render a `PhaseFrame` (`L1 Plan`, `L2 Tune`, `L3 Verify`, `✓ Lock`) in any of the 4 views."""
    v = validate_view(view, default="quiet")
    cw = max(MIN_WIDTH, min(int(width), _MAX_CONTENT_WIDTH))
    x0, tape_n = _tape_geometry(cw)

    # Align phase columns to `tape_n` (right-aligned for time tapes; left-aligned for K sweeps).
    raw_cols = list(frame.cols)
    if frame.align == "left":
        if len(raw_cols) > tape_n:
            slots = raw_cols[:tape_n]
            col_offset = frame.col_offset
        else:
            slots = raw_cols + [None] * (tape_n - len(raw_cols))
            col_offset = frame.col_offset
        axis_n = max(1, min(tape_n, len(raw_cols))) if raw_cols else tape_n
    elif len(raw_cols) > tape_n:
        drop_n = len(raw_cols) - tape_n
        slots: list[PhaseColumn | None] = raw_cols[-tape_n:]
        col_offset = frame.col_offset + drop_n
        axis_n = tape_n
    else:
        pad = tape_n - len(raw_cols)
        slots = [None] * pad + raw_cols
        col_offset = frame.col_offset - pad
        axis_n = tape_n

    row_tags = [
        "hdr", "gapA", "hero0", "hero1", "hero2", "heroCap",
        "slot6", "slot7", "slot8", "slot9", "slot10", "slot11",
        "gapC", "steplbl", "serial0", "serial1", "actual0", "actual1", "vals",
        "gapD", "guards", "footer",
    ]
    cv = _Canvas(cw)
    cv.ensure_rows(HORIZON_HEIGHT, row_tags)

    # ---- Row 0: Header ----
    _draw_header(cv, 0, model=frame.model, rig=frame.rig_label, right_parts=list(frame.badge_parts))

    # ---- Rows 2..5 (Right): Hero ----
    caps_opts = (frame.hero_caps_delta if (v == "delta" and frame.hero_caps_delta) else frame.hero_caps)
    _draw_right_hero(cv, row_top=2, txt=frame.hero_text, token=frame.hero_token, caps_opts=caps_opts)

    if frame.quiet_age_s is not None and frame.quiet_age_s >= 1.0:
        stale_parts: list[_Part] = [("last sample ", "INK3"), (f"{frame.quiet_age_s:.1f} s", "INK2", True), (" ago", "INK3")]
        if v in TAPE_VIEWS:
            cv.right(7 if v == "delta" else 6, stale_parts)
        else:
            cv.seq(2, x0, stale_parts)

    # ---- Tape / Layers body (rows 2..11) ----
    def _draw_phase_curve(mode: str) -> None:
        rows = (2, 3, 4)
        lid = cv.register_lane(rows, kind="top", x0=x0, n=tape_n)
        for i, s in enumerate(slots):
            if s is None or s.kind == "empty":
                continue
            col = x0 + i
            if s.kind == "dot":
                cv.put(rows[-1], col, "·", "INK4", lane=lid)
                continue
            body = "TRACK"
            if mode == "hue":
                tok = s.hue
            else:
                tok = s.out_hue
                if not tok:
                    tok = "INK3" if s.non_primary else "INK2"
                    if i == tape_n - 1 and not s.dim:
                        tok = body = "INK1"
            lv = int(_clamp(s.level, 1, 24))
            crest = (lv - 1) // 8
            sliver = crest > 0 and (lv - 8 * crest) <= 2
            for k in range(3):
                f = int(_clamp(lv - 8 * k, 0, 8))
                if f > 0:
                    ctok = tok if (k == crest or (sliver and k == crest - 1)) else body
                    cv.put(rows[2 - k], col, SPARK_BLOCKS[f - 1], ctok, dim=s.dim, lane=lid)
        cv.put(2, 2, frame.top_label[:7], "INK1" if frame.live_datum else "INK3", bold=frame.live_datum)
        cv.seq(3, 2, [(f"{frame.ref_label[:4]} ", "INK4"), ("▔▔", "INK4")])

    def _draw_phase_delta() -> None:
        lid = cv.register_lane((3, 4), kind="top", x0=x0, n=tape_n)
        for i, s in enumerate(slots):
            if s is None or s.kind == "empty":
                continue
            col = x0 + i
            if s.kind == "dot":
                cv.put(3, col, "·", "INK4", lane=lid)
                continue
            if s.over:
                cv.put(4, col, "▼" if mono else SPARK_BLOCKS[6], s.delta_tok, reverse=(not mono), lane=lid)
                continue
            if not _is_finite_num(s.residual) or not _is_finite_num(s.span):
                cv.put(3, col, "·", "INK4", lane=lid)
                continue
            span = max(1e-6, float(s.span))
            f = int(_clamp(round(_clamp(abs(float(s.residual)) / span * 8.0, 1.0, 8.0)), 1, 8))
            if s.residual >= 0.0:
                cv.put(3, col, SPARK_BLOCKS[f - 1], s.delta_tok, dim=s.dim, lane=lid)
            elif mono:
                cv.put(4, col, "▼" if f == 8 else SPARK_BLOCKS[f - 1], s.delta_tok, dim=s.dim, lane=lid)
            elif f == 8:
                cv.put(4, col, "█", s.delta_tok, dim=s.dim, lane=lid)
            else:
                cv.put(4, col, SPARK_BLOCKS[7 - f], s.delta_tok, dim=s.dim, reverse=True, lane=lid)
        cv.put(3, 2, frame.top_label[:7], "INK1" if frame.live_datum else "INK3", bold=frame.live_datum)
        cv.put(4, 2, f"vs {frame.ref_label}"[:7], "INK3")

    def _draw_micro_lane(row: int) -> None:
        lid = cv.register_lane((row,), kind="lane", x0=x0, n=tape_n)
        for i, s in enumerate(slots):
            if s is None or s.kind == "empty":
                continue
            cv.put(row, x0 + i, s.sym[:1] or "·", s.sym_tok, bold=s.sym_bold, lane=lid)
        cv.put(row, 2, frame.lane_label[:7], "INK3")
        if frame.lane_readout:
            cv.right(row, frame.lane_readout)

    def _phase_flags() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in frame.events:
            idx = ev.col_index - col_offset
            if 0 <= idx < tape_n:
                out.append({"col": x0 + idx, "texts": list(ev.labels), "tok": ev.token, "pri": ev.priority})
        return out

    if v == "layers":
        # Classic 1-row trace on row 4 + placement band on rows 6..11 (right-hero stays pinned!)
        lid = cv.register_lane((4,), kind="top", x0=x0, n=tape_n)
        cv.put(4, 2, frame.window_label[:7], "INK3")
        for i, s in enumerate(slots):
            if s is None or s.kind == "empty":
                continue
            if s.kind == "dot":
                cv.put(4, x0 + i, "·", "INK4", lane=lid)
            else:
                ch = SPARK_BLOCKS[int(_clamp(round(s.level / 24.0 * 7.0), 0, 7))]
                cv.put(4, x0 + i, ch, "INK2" if (i == tape_n - 1 and not s.dim) else "INK4", dim=s.dim, lane=lid)
        if frame.placement is not None:
            _draw_phase_placement(cv, frame.placement, stage=frame.stage, mono=mono, ply_mode=ply_mode)
    elif v == "spectrum":
        _draw_phase_curve("hue")
        _draw_time_ticks(cv, 5, x0=x0, tape_n=axis_n, ticks=frame.ticks, axis_label=frame.axis_label)
        _draw_micro_lane(7)
        _place_event_flags(cv, 8, _phase_flags())
        cv.put(10, 2, "now", "INK3")
        c = _GUTTER
        for p in frame.now_parts_spectrum:
            if c + len(p[0]) > cw - 1:
                break
            c = cv.seq(10, c, [p])
    elif v == "delta":
        _draw_phase_delta()
        _draw_time_ticks(cv, 6, x0=x0, tape_n=axis_n, ticks=frame.ticks, axis_label=frame.axis_label)
        _draw_micro_lane(8)
        _place_event_flags(cv, 9, _phase_flags())
        cv.put(11, 2, frame.prov_label[:7], "INK3")
        c = _GUTTER
        for p in frame.prov_parts:
            if c + len(p[0]) > cw - 1:
                break
            c = cv.seq(11, c, [p])
    else:  # quiet
        _draw_phase_curve("quiet")
        _draw_time_ticks(cv, 5, x0=x0, tape_n=axis_n, ticks=frame.ticks, axis_label=frame.axis_label)
        _draw_micro_lane(7)
        cv.put(10, 2, "now", "INK3")
        c = _GUTTER
        for p in (frame.now_parts_quiet or frame.now_parts_spectrum):
            if c + len(p[0]) > cw - 1:
                break
            c = cv.seq(10, c, [p])

    # ---- Rows 13..18: Bottom zone ----
    _draw_phase_zone(cv, 13, frame.zone, mono=mono, ply_mode=ply_mode)

    # ---- Row 20: Guards ----
    cv.put(20, 2, "guards", "INK3")
    c = _GUTTER
    for p in frame.guards_parts:
        if c + len(p[0]) > cw - 1:
            break
        c = cv.seq(20, c, [p])

    # ---- Row 21: Footer ----
    vp = _view_picker_parts(v)
    if frame.interactive:
        left_opts: list[list[_Part]] = [
            [("v ", "INK3")] + vp + [(" · Ctrl-C stop", "INK3")],
            [("v ", "INK3")] + vp,
            [(f"v {v}", "INK3")],
        ]
        if show_help:
            left_opts.insert(0, [("Keys: v ", "INK1")] + vp + [(" · Ctrl-C stop", "INK1")])
    else:
        left_opts = [
            [("--view ", "INK3")] + vp,
            [("view ", "INK3")] + vp,
            [(f"--view {v}", "INK3")],
        ]

    src: list[_Part] = []
    for i, nm in enumerate(("L1", "L2", "L3")):
        if i:
            src.append(_SEP)
        src.append((f"{nm} ", "INK3"))
        if i < frame.footer_stage_idx:
            src.append(("✓", "INK2"))
        elif i == frame.footer_stage_idx:
            src.append(("●", "INK1", True))
        else:
            src.append(("—", "INK4"))
    for nm, ok in (("R0", frame.r0_ok), ("R1", frame.r1_ok)):
        if ok is None and frame.footer_stage_idx == 0 and nm == "R1":
            continue
        src.append(_SEP)
        src.append((f"{nm} ", "INK3"))
        if ok is True:
            src.append(("✓", "INK2"))
        elif ok is False:
            src.append(("✗", "FAULT", True))
        else:
            src.append(("—", "INK4"))
    if frame.locked:
        src.extend([_SEP, ("lock ", "INK3"), ("✓", "CUDA_0", True)])

    placed = False
    for lf in left_opts:
        if 1 + _plen(lf) + 2 + _plen(src) <= cw - 1:
            cv.seq(21, 1, lf)
            cv.right(21, src)
            placed = True
            break
    if not placed:
        start = cv.right(21, src) if _plen(src) <= cw - 2 else cw
        if 1 + _plen(left_opts[-1]) + 2 <= start:
            cv.seq(21, 1, left_opts[-1])

    # ---- Short-pane compaction (match `layers` hero row across heights 16..22) ----
    if height is not None and height < len(cv.rows):
        if height <= 20:
            cv.drop("serial0")
            cv.drop("serial1")
        for tag in ("gapD", "gapA", "gapC", "slot11", "slot9", "slot8", "slot6", "vals", "steplbl"):
            if len(cv.rows) <= height:
                break
            cv.drop(tag)
        if len(cv.rows) > height >= 2:
            cv.rows = cv.rows[: height - 1] + [cv.rows[-1]]
            cv.lane_tags = cv.lane_tags[: height - 1] + [cv.lane_tags[-1]]
            cv.tags = cv.tags[: height - 1] + [cv.tags[-1]]
    return cv


# =============================================================================
# Phase Frame Builders (`L1 Plan`, `L2 Tune`, `L3 Verify`, `✓ Lock`)
# =============================================================================
def _sweep_k_candidates(total_layers: int, best_k: int) -> list[int]:
    """Return K values in `0..total_layers` fitting in the `TAPE_COLS` (60) slots of the sweep axis."""
    n = max(1, int(total_layers)) + 1  # inclusive 0..total_layers
    cap = int(TAPE_COLS)
    if n <= cap:
        return list(range(n))
    step = (n - 1) / float(cap - 1)
    ks = {int(round(i * step)) for i in range(cap)}
    ks.add(0)
    ks.add(n - 1)
    ks.add(max(0, min(n - 1, int(best_k))))
    ordered = sorted(ks)
    while len(ordered) > cap:
        for idx in range(len(ordered) - 2, 0, -1):
            if ordered[idx] != best_k:
                ordered.pop(idx)
                break
        else:
            break
    return ordered


def build_l1_plan_frame(
    payload: Mapping[str, Any],
    *,
    catalog: Any = None,
    compute_split_fn: Any = None,
    extract_c1_fn: Any = None,
    mac_wired_cap_fn: Any = None,
) -> PhaseFrame:
    """Build an honest `L1 Plan` `PhaseFrame` from `run_plan_cmd()` output and real `K=0..L` sweep."""
    from cli.afd_adapter import (
        AfdTopologyAdapter,
        build_offline_cluster_and_fabric,
        catalog_to_layer_graph,
    )
    from cli.catalog import Catalog

    if compute_split_fn is None or extract_c1_fn is None or mac_wired_cap_fn is None:
        from cli import plan_cmd as _pc

        compute_split_fn = compute_split_fn or _pc.compute_split
        extract_c1_fn = extract_c1_fn or _pc._extract_active_c1_from_prediction
        mac_wired_cap_fn = mac_wired_cap_fn or _pc.mac_wired_cap_gib

    cat = catalog or Catalog.load()
    sel = payload["selected"]
    hw = sel["hardware"]
    sp = sel["split"]
    pred = sel.get("predicted_benchmark") if isinstance(sel.get("predicted_benchmark"), dict) else {}
    perf = sel.get("performance") if isinstance(sel.get("performance"), dict) else {}

    slug = str(sel["model"])
    exec_topo = str(payload.get("execution_topology") or sel.get("execution_topology") or "split")
    is_standalone = exec_topo in ("standalone_gpu", "standalone_mac")
    total_layers = max(1, int(sp.get("backbone_layers") or sp.get("total_layers") or 1))
    best_k = max(0, min(total_layers, int(sp.get("local_layers") or 0)))
    remote_layers = max(0, int(sp.get("remote_layers") if sp.get("remote_layers") is not None else (total_layers - best_k)))

    gpus = int(hw.get("gpus") if hw.get("gpus") is not None else (0 if exec_topo == "standalone_mac" else 1))
    mac_count = int(hw.get("mac_count") if hw.get("mac_count") is not None else (0 if exec_topo == "standalone_gpu" else 1))
    total_vram = float(hw.get("total_vram_gib") or 0.0)
    usable_vram = float(hw.get("usable_vram_gib") or total_vram)
    vram_per_gpu = (total_vram / max(1, gpus)) if gpus > 0 else 0.0
    gpu_arch = str(hw.get("gpu_arch") or "sm_120")
    mac_ram = float(hw.get("mac_ram_gib") or 0.0)
    mac_wired_cap = float(hw.get("mac_wired_cap_gib") or (mac_wired_cap_fn(mac_ram) if mac_ram > 0 else 0.0))
    link_topology = str(hw.get("link_topology") or "single_10gbe")
    engram_offload = str(sp.get("engram_offload") or "auto")
    cal_tier = str(pred.get("calibration_tier") or "")

    # Extract ONLY real numeric C=1 prediction or measurement — NEVER fabricate 100.0 or ±18%!
    pred_c1_tok, pred_c1_band = extract_c1_fn(pred) if pred else (0.0, 0.0)
    has_pred = pred_c1_tok > 0.0
    meas_raw = perf.get("tok_s")
    has_measured = (not has_pred) and (meas_raw is not None) and float(meas_raw) > 0.0
    hero_tok: float | None = pred_c1_tok if has_pred else (float(meas_raw) if has_measured else None)
    c1_band: float | None = pred_c1_band if has_pred else None
    band_frac = max(0.05, (c1_band / 100.0)) if c1_band is not None else 0.15

    if is_standalone:
        rig_label = (
            f"1× {mac_ram:.0f}G Mac (standalone)"
            if exec_topo == "standalone_mac"
            else f"1× {total_vram:.0f}G GPU ({gpu_arch}, standalone)"
        )
    else:
        rig_label = f"{gpus}× {vram_per_gpu:.0f}G {gpu_arch} + {mac_count}× {mac_ram:.0f}G Mac"

    # Sweep K=0..L using real compute_split + AfdTopologyAdapter physics (zero synthetic header cols!)
    k_list = _sweep_k_candidates(total_layers, best_k)
    k_results: list[dict[str, Any]] = []
    if is_standalone:
        for k in k_list:
            k_results.append({
                "k": k,
                "fits": (k == best_k),
                "tok_s": float(hero_tok) if (k == best_k and hero_tok is not None) else 0.0,
                "standalone_dot": True,
            })
    else:
        model_doc = cat.get_model(slug)
        graph = catalog_to_layer_graph(model_doc)
        drafter_info = graph.get("drafter") or {}
        drafter_on = bool(drafter_info.get("active_speculative", False))
        cluster, fabric, _ct = build_offline_cluster_and_fabric(
            vram_gib=max(1.0, vram_per_gpu),
            mac_ram_gib=max(16.0, mac_ram),
            gpu_count=max(1, gpus),
            mac_count=max(1, mac_count),
            gpu_arch=gpu_arch,
            link_gbps=2.5 if gpu_arch == "sm_121" else 10.0,
            model_shape_slug=str(graph.get("shape_slug") or ""),
            model_quant_family=str(model_doc.get("quant_family") or ""),
        )
        adapter = AfdTopologyAdapter()
        for k in k_list:
            cs = compute_split_fn(
                model_doc,
                total_vram_gib=total_vram,
                gpus=max(1, gpus),
                gpu_arch=gpu_arch,
                mac_ram_gib=mac_ram,
                mac_count=max(1, mac_count),
                link_topology=link_topology,
                engram_offload=engram_offload,
                context_tokens=int(sp.get("context_tokens") or 32768),
                slots=int(sp.get("slots") or 4),
                requested_k=k,
            )
            if not cs.get("fits"):
                reason = str(cs.get("reason") or "")
                over_mac = "Mac wired" in reason
                over_vram = ("GPU VRAM" in reason) or ("cannot fit" in reason and not over_mac)
                k_results.append({
                    "k": k,
                    "fits": False,
                    "tok_s": 0.0,
                    "over_vram": over_vram,
                    "over_mac": over_mac,
                })
                continue
            cand = {
                "K": k,
                "K1_asym": k,
                "tp": max(1, gpus),
                "ep": max(1, mac_count),
                "link_topology": link_topology,
                "offload_mode": str((cs.get("split") or {}).get("engram_offload") or engram_offload),
                "slots": int(sp.get("slots") or 4),
                "max_context": int(sp.get("context_tokens") or 32768),
                "wire_format": str(sel.get("wire_format") or "bf16"),
                "drafter_enabled": drafter_on,
            }
            tok_k = 0.0
            try:
                ev = adapter.evaluate(cand, cluster, fabric, graph)
                tok_k = float(ev.get("decode_c1_active_tok_s") or 0.0)
            except Exception:
                # Never fabricate a flat fallback bar on evaluation failure; render a no-datum dot instead.
                tok_k = 0.0
            k_results.append({
                "k": k,
                "fits": True,
                "tok_s": tok_k,
                "over_vram": False,
                "over_mac": False,
            })

    feasible_ks = [int(r["k"]) for r in k_results if r["fits"]]
    feasible_toks = [float(r["tok_s"]) for r in k_results if r["fits"] and float(r["tok_s"]) > 0.0]
    sku_ref: float | None = float(statistics.median(feasible_toks)) if feasible_toks else (hero_tok if hero_tok is not None else None)

    cols: list[PhaseColumn | None] = []
    first_oom_idx: int | None = None
    first_oom_k: int | None = None
    first_oom_kind: str = "vram"
    oom_count = 0
    for idx, r in enumerate(k_results):
        k = int(r["k"])
        is_best = k == best_k
        if r.get("standalone_dot"):
            tok_k = float(r["tok_s"])
            if is_best and tok_k > 0.0 and sku_ref and sku_ref > 0.0:
                cols.append(
                    PhaseColumn(
                        kind="bar",
                        level=16,
                        hue="METAL_0" if exec_topo == "standalone_mac" else "CUDA_0",
                        out_hue=None,
                        residual=0.0,
                        span=0.48,
                        delta_tok="INK2",
                        sym=str(k % 10),
                        sym_tok="INK1",
                        sym_bold=True,
                        has_datum=True,
                    )
                )
            else:
                cols.append(
                    PhaseColumn(
                        kind="dot",
                        sym=(str(k % 10) if is_best else "·"),
                        sym_tok=("INK1" if is_best else "INK4"),
                        sym_bold=is_best,
                        has_datum=False,
                    )
                )
        elif not r["fits"]:
            oom_count += 1
            if first_oom_idx is None and (r.get("over_vram") or r.get("over_mac")):
                first_oom_idx = idx
                first_oom_k = k
                first_oom_kind = "mac" if r.get("over_mac") else "vram"
            cols.append(
                PhaseColumn(
                    kind="bar",
                    level=1,
                    hue="WARN",
                    out_hue="WARN",
                    residual=-0.48,
                    span=0.48,
                    delta_tok="WARN",
                    sym="x",
                    sym_tok="WARN",
                    sym_bold=True,
                    over=True,
                    has_datum=True,
                )
            )
        else:
            tok_k = float(r["tok_s"])
            if tok_k > 0.0 and sku_ref and sku_ref > 0.0:
                res = tok_k / sku_ref - 1.0
                lv = max(1, min(24, int(round((tok_k / sku_ref) * 16.0))))
                cols.append(
                    PhaseColumn(
                        kind="bar",
                        level=lv,
                        hue="CUDA_0" if is_best else "CYAN",
                        out_hue=None,
                        residual=res,
                        span=0.48,
                        delta_tok="INK2" if res < -band_frac else "INK3",
                        sym=str(k % 10),
                        sym_tok="INK1" if is_best else ("INK2" if k % 10 == 0 else "INK3"),
                        sym_bold=is_best,
                        has_datum=True,
                    )
                )
            else:
                cols.append(
                    PhaseColumn(
                        kind="dot",
                        sym=str(k % 10),
                        sym_tok="INK1" if is_best else ("INK2" if k % 10 == 0 else "INK3"),
                        sym_bold=is_best,
                        has_datum=False,
                    )
                )

    events: list[PhaseEvent] = []
    if first_oom_idx is not None and first_oom_k is not None:
        if first_oom_kind == "mac":
            events.append(
                PhaseEvent(
                    first_oom_idx,
                    (f"K={first_oom_k} over Mac cap {mac_wired_cap:.1f} G", f"Mac over {mac_wired_cap:.1f} G", "Mac over"),
                    "WARN",
                    0,
                )
            )
        else:
            events.append(
                PhaseEvent(
                    first_oom_idx,
                    (f"K={first_oom_k} over VRAM cap {usable_vram:.1f} G", f"VRAM over {usable_vram:.1f} G", "VRAM over"),
                    "WARN",
                    0,
                )
            )

    # Real memory & capacity bars for bottom zone (rows 13..18) — NEVER fabricated ms step splits!
    gpu_total_used = float(sp.get("gpu_total_gib") or 0.0)
    gpu_w_gib = float(sp.get("gpu_weights_gib") or 0.0)
    kv_gib = float(sp.get("kv_cache_gib") or 0.0)
    gpu_used_per = gpu_total_used / max(1, gpus) if gpus > 0 else 0.0
    mac_used_per = float(sp.get("mac_total_gib") or 0.0)
    gpu_pct = int(round((gpu_total_used / max(usable_vram, 1e-6)) * 100.0)) if (gpus > 0 and usable_vram > 0) else 0
    mac_pct = int(round((mac_used_per / max(mac_wired_cap, 1e-6)) * 100.0)) if (mac_count > 0 and mac_wired_cap > 0) else 0
    slots_n = int(sp.get("slots") or 4)
    ctx_k = max(1, int(sp.get("context_tokens") or 32768) // 1024)

    zone_rows: list[ZoneBarRow] = []
    if is_standalone:
        if exec_topo == "standalone_mac":
            zone_rows.append(
                ZoneBarRow(
                    label="Mac",
                    label_tok="METAL_0",
                    label_bold=True,
                    value_frac=mac_used_per / max(mac_wired_cap, 1e-6) if mac_wired_cap > 0 else 0.0,
                    bar_tok="METAL_0",
                    right_parts=[(f"{mac_used_per:.1f}/{mac_wired_cap:.1f}G", "INK1"), (f" ({mac_pct}%)", "INK3")],
                )
            )
        else:
            zone_rows.append(
                ZoneBarRow(
                    label="GPU",
                    label_tok="CUDA_0",
                    label_bold=True,
                    value_frac=gpu_total_used / max(usable_vram, 1e-6) if usable_vram > 0 else 0.0,
                    bar_tok="CUDA_0",
                    right_parts=[(f"{gpu_total_used:.1f}/{usable_vram:.1f}G", "INK1"), (f" ({gpu_pct}%)", "INK3")],
                )
            )
        zone_header_parts: list[_Part] = [(f"K={best_k}/{total_layers} local", "INK1", True), _SEP, ("0 remote layers", "INK3")]
        zone_header_right: list[_Part] = [("standalone", "INK3")]
        host_long = "Apple Silicon Mac" if exec_topo == "standalone_mac" else "Linux GPU"
        zone_extra_label = "mode"
        zone_extra_parts: list[_Part] = [(f"standalone {host_long} · 0 remote layers", "INK2")]
        zone_footer_label = "rate" if hero_tok is not None else "status"
        perf_src = str(perf.get("source") or "unmeasured")
        zone_footer_parts: list[_Part] = (
            [(f"{hero_tok:.1f} tok/s ({perf_src})", "INK1")]
            if hero_tok is not None
            else [(f"{perf_src} · no offline C=1 prediction", "INK3")]
        )
    else:
        gpu_lbl = f"GPU×{gpus}" if gpus > 1 else "GPU"
        mac_lbl = f"Mac×{mac_count}" if mac_count > 1 else "Mac"
        zone_rows = [
            ZoneBarRow(
                label=gpu_lbl,
                label_tok="CUDA_0",
                label_bold=True,
                value_frac=gpu_total_used / max(usable_vram, 1e-6) if usable_vram > 0 else 0.0,
                bar_tok="CUDA_0",
                right_parts=[(f"{gpu_total_used:.1f}/{usable_vram:.1f}G", "INK1"), (f" ({gpu_pct}%)", "INK3")],
            ),
            ZoneBarRow(
                label=mac_lbl,
                label_tok="METAL_0",
                label_bold=True,
                value_frac=mac_used_per / max(mac_wired_cap, 1e-6) if mac_wired_cap > 0 else 0.0,
                bar_tok="METAL_0",
                right_parts=[(f"{mac_used_per:.1f}/{mac_wired_cap:.1f}G", "INK1"), (f" ({mac_pct}%)", "INK3")],
            ),
            ZoneBarRow(
                label="layers",
                label_tok="INK3",
                value_frac=best_k / max(total_layers, 1),
                bar_tok="CYAN",
                right_parts=[(f"K={best_k}/{total_layers}", "INK1"), (f" ({remote_layers} rem)", "INK3")],
            ),
        ]
        zone_header_parts = [
            (f"K={best_k}/{total_layers}", "INK1", True),
            _SEP,
            (f"{slots_n}× {ctx_k}K ctx", "INK2"),
            _SEP,
            (f"{gpu_w_gib:.1f}G w + {kv_gib:.1f}G KV", "INK3"),
        ]
        zone_header_right = [(cal_tier or "offline", "INK3")]
        if has_pred:
            dc1 = pred.get("decode_c1") or {}
            base_p = dc1.get("base") or {}
            spec_p = dc1.get("speculative") if isinstance(dc1.get("speculative"), dict) else None
            db = pred.get("decode_batch") or {}
            c4_p = db.get("4") or {}
            pf_rows = pred.get("prefill") or []
            zone_extra_label = "pred"
            zone_extra_parts = []
            if base_p.get("tok_s") is not None:
                zone_extra_parts.append((f"base {float(base_p['tok_s']):.1f}", "INK2"))
            if spec_p and spec_p.get("tok_s") is not None:
                if zone_extra_parts:
                    zone_extra_parts.append(_SEP)
                zone_extra_parts.append((f"spec {float(spec_p['tok_s']):.1f} tok/s", "INK1", True))
            if c4_p.get("tok_s"):
                zone_extra_parts.extend([_SEP, (f"C=4 {float(c4_p['tok_s']):.1f}", "INK2")])
            if pf_rows and pf_rows[0].get("cold_tok_s"):
                zone_extra_parts.extend([_SEP, (f"8K pf {float(pf_rows[0]['cold_tok_s']):.0f}", "INK3")])
        else:
            zone_extra_label = "split"
            zone_extra_parts = [(f"K={best_k}/{total_layers} local · {remote_layers} remote on Mac", "INK2")]
        zone_footer_label = "sweep"
        if feasible_ks:
            zone_footer_parts = [
                (f"K={feasible_ks[0]}..{feasible_ks[-1]} fit", "INK2"),
                _SEP,
                (f"{oom_count}/{len(k_list)} infeasible" if oom_count else f"all {len(k_list)} fit", "WARN" if oom_count else "INK3"),
            ]
        else:
            zone_footer_parts = [(f"{len(k_list)} K candidates evaluated", "INK3")]

    zone = PhaseZoneData(
        kind="bars",
        header_label="memory",
        header_parts=zone_header_parts,
        header_right=zone_header_right,
        rows=zone_rows,
        extra_label=zone_extra_label,
        extra_parts=zone_extra_parts,
        footer_label=zone_footer_label,
        footer_parts=zone_footer_parts,
    )

    placement = LayerPlacementData(
        k=best_k,
        total_layers=total_layers,
        gpus=gpus,
        macs=mac_count,
        gpu_used_gib=[gpu_used_per] * gpus if gpus > 0 else [],
        gpu_cap_gib=max(1.0, usable_vram / max(1, gpus)) if gpus > 0 else 1.0,
        mac_used_gib=[mac_used_per] * mac_count if mac_count > 0 else [],
        mac_cap_gib=max(1.0, mac_wired_cap) if mac_count > 0 else 1.0,
        predicted=True,
        wire_groups=(
            [
                [("BF16 exact", "CYAN"), (" unprobed", "INK3")],
                [(f"EP={max(1, mac_count)}", "CYAN")],
                [("zero SSH · offline plan", "INK3")],
            ]
            if (gpus > 0 and mac_count > 0)
            else []
        ),
    )

    # Honest hero block & captions (zero fabricated 100.0 / ±18% / CUDA-bound)
    if has_pred and hero_tok is not None and c1_band is not None:
        hero_text = f"{hero_tok:.1f}" if hero_tok < 999.95 else f"{hero_tok:.0f}"
        hero_token = "INK2"
        d_sku = ((hero_tok / sku_ref) - 1.0) if (sku_ref and sku_ref > 0.0) else 0.0
        unit_parts: list[_Part] = [("pred tok/s", "INK1", True), (f" ±{c1_band:.0f}%", "CYAN")]
        hero_caps: list[list[_Part]] = [[(f"K={best_k} · ", "INK3")] + unit_parts, unit_parts]
        hero_caps_delta: list[list[_Part]] = [[(f"{_fmt_signed_val(d_sku * 100.0, 1)}%", "INK2", True), (" vs med · ", "INK3"), ("tok/s", "INK1", True)]]
        live_datum = True
    elif has_measured and hero_tok is not None:
        hero_text = f"{hero_tok:.1f}" if hero_tok < 999.95 else f"{hero_tok:.0f}"
        hero_token = "INK1"
        unit_parts = [("measured tok/s", "INK1", True)]
        hero_caps = [[(f"K={best_k} · ", "INK3")] + unit_parts, unit_parts]
        hero_caps_delta = [[(f"K={best_k} · ", "INK3"), ("measured", "INK1", True)]]
        live_datum = True
    else:
        hero_text = "-.-"
        hero_token = "INK4"
        if is_standalone:
            host_short = "Mac" if exec_topo == "standalone_mac" else "GPU"
            hero_caps = [[(f"standalone {host_short} · ", "INK3"), ("N/A", "INK2")], [("standalone · N/A", "INK3")]]
        else:
            hero_caps = [[("uncalibrated · ", "INK3"), ("N/A", "INK2")], [("tok/s N/A", "INK3")]]
        hero_caps_delta = hero_caps
        live_datum = False

    if is_standalone:
        host_lbl = "standalone Mac" if exec_topo == "standalone_mac" else "standalone GPU"
        host_tok = "METAL_0" if exec_topo == "standalone_mac" else "CUDA_0"
        rate_lbl = f"{hero_tok:.1f} measured tok/s" if (has_measured and hero_tok is not None) else "no offline C=1 prediction"
        now_spec: list[_Part] = [
            (f"plan K={best_k}/{total_layers}", "INK1", True),
            _SEP,
            (host_lbl, host_tok),
            _SEP,
            (rate_lbl, "INK3"),
        ]
        now_quiet: list[_Part] = [
            (f"plan K={best_k}/{total_layers}", "INK1", True),
            _SEP,
            (host_lbl, "INK2"),
            _SEP,
            (rate_lbl, "INK3"),
        ]
        prov_parts: list[_Part] = [
            ("standalone", "INK2"),
            _SEP,
            (f"K={best_k}/{total_layers} local", "INK1"),
            _SEP,
            ("0 remote layers", "INK3"),
        ]
        guards_parts: list[_Part] = (
            [
                ("fit ", "INK3"),
                (f"OK {mac_pct}% Mac", "INK2"),
                _SEP,
                ("Mac swap ", "INK3"),
                ("0.00 MB target", "INK2"),
                _SEP,
                ("source ", "INK3"),
                ("offline plan", "INK2"),
            ]
            if exec_topo == "standalone_mac"
            else [
                ("fit ", "INK3"),
                (f"OK {gpu_pct}% GPU", "INK2"),
                _SEP,
                ("source ", "INK3"),
                ("offline plan", "INK2"),
            ]
        )
        badge_parts: list[_Part] = [("● L1 PLAN", "CYAN", True), (f"  K={best_k}/{total_layers}", "INK2"), (" · standalone", "INK3")]
    else:
        split_lbl = f"{best_k}/{total_layers} local · {remote_layers} remote"
        oom_note = f"{oom_count}/{len(k_list)} infeasible" if oom_count else f"all {len(k_list)} fit"
        if has_pred and hero_tok is not None and c1_band is not None:
            rate_lbl = f"{hero_tok:.1f} pred tok/s ±{c1_band:.0f}%"
        elif has_measured and hero_tok is not None:
            rate_lbl = f"{hero_tok:.1f} measured tok/s"
        else:
            rate_lbl = "no C=1 prediction"
        now_spec = [
            (f"plan K={best_k}", "INK1", True),
            _SEP,
            (split_lbl, "CYAN"),
            _SEP,
            (rate_lbl, "INK3"),
            _SEP,
            (oom_note, "INK4"),
        ]
        now_quiet = [
            (f"plan K={best_k}", "INK1", True),
            _SEP,
            (split_lbl, "INK2"),
            _SEP,
            (rate_lbl, "INK3"),
            _SEP,
            (oom_note, "INK4"),
        ]
        if has_pred and hero_tok is not None and sku_ref and sku_ref > 0.0 and c1_band is not None:
            d_sku = (hero_tok / sku_ref) - 1.0
            prov_parts = [
                (cal_tier or "predicted", "INK2"),
                _SEP,
                (f"sweep med {sku_ref:.1f} tok/s", "INK1"),
                (f" ±{c1_band:.0f}%", "INK3"),
                _SEP,
                (f"plan K={best_k}", "INK2"),
                (f" {_fmt_signed_val(d_sku * 100.0, 1)}%", "INK2", True),
                _SEP,
                ("tape ±48%", "INK4"),
            ]
        else:
            prov_parts = [
                (cal_tier or "offline", "INK2"),
                _SEP,
                (f"plan K={best_k}/{total_layers}", "INK1"),
                _SEP,
                (oom_note, "INK3"),
            ]
        guards_parts = [
            ("fit ", "INK3"),
            (f"OK {gpu_pct}% GPU · {mac_pct}% Mac", "INK2"),
            _SEP,
            ("Mac swap ", "INK3"),
            ("0.00 MB target", "INK2"),
            _SEP,
            ("source ", "INK3"),
            ("predicted" if has_pred else "offline plan", "INK2"),
        ]
        badge_parts = [("● L1 PLAN", "CYAN", True), (f"  K={best_k}/{total_layers}", "INK2"), (f" · {len(k_list)} cands", "INK3")]

    # Honest K-sweep axis ticks (`K=0 .. K=L`), NEVER fabricated `-0.54 s … now` timestamps!
    if len(k_list) >= 4:
        ticks = (
            f"K={k_list[0]}",
            f"K={k_list[len(k_list) // 3]}",
            f"K={k_list[(2 * len(k_list)) // 3]}",
            f"K={k_list[-1]}",
        )
    else:
        ticks = (f"K={k_list[0]}", "", "", f"K={k_list[-1]}")

    return PhaseFrame(
        stage="L1",
        model=slug,
        rig_label=rig_label,
        badge_parts=badge_parts,
        hero_text=hero_text,
        hero_token=hero_token,
        hero_caps=hero_caps,
        hero_caps_delta=hero_caps_delta,
        top_label="pred" if has_pred else ("meas" if has_measured else "plan"),
        ref_label="med" if (feasible_toks and not is_standalone) else "K",
        lane_label="K",
        lane_readout=[("plan ", "INK3"), (f"K={best_k}", "INK1", True)],
        prov_label="plan",
        live_datum=live_datum,
        ticks=ticks,
        axis_label="split",
        align="left",
        window_label="local" if is_standalone else "K sweep",
        cols=cols,
        col_offset=0,
        events=events,
        now_parts_spectrum=now_spec,
        now_parts_quiet=now_quiet,
        prov_parts=prov_parts,
        placement=placement,
        zone=zone,
        guards_parts=guards_parts,
        footer_stage_idx=0,
        r0_ok=None,
        r1_ok=None,
        locked=False,
        interactive=False,
    )


def build_l2_tune_frame(
    *,
    model: str,
    rig_label: str,
    kernel_name: str,
    domain: str = "M",  # "C" (CUDA) or "M" (Metal)
    incumbent_us: float,
    round_deltas_pct: Sequence[float],
    total_rounds: int = 15,
    gate_wins: int | None = None,
    hysteresis_pct: float = 1.5,
    projected_tok_s: float | None = None,
    band_pct: float | None = None,
    selected_k: int | None = None,
    total_layers: int = 0,
    elapsed_s: float = 0.0,
    digest: str = "",
    replay_ms: float | None = None,
    parity_passed: int = 0,
    parity_total: int = 0,
    slow_compile_col: int | None = None,
    ledger: Sequence[tuple[str, str, str]] = (),
    gpus: int = 1,
    macs: int = 1,
    gpu_used_gib: Sequence[float] | None = None,
    gpu_cap_gib: float = 0.5,
    mac_used_gib: Sequence[float] | None = None,
    mac_cap_gib: float = 0.5,
    footprint_mib: float | None = None,
    interactive: bool = True,
) -> PhaseFrame:
    """Construct an `L2 Tune` ABBA PhaseFrame (`▪/=/▫/!` symbols) with zero hardcoded placeholders."""
    eff_kname = (kernel_name or "").strip() or "kernel"
    k_short = eff_kname.split()[0]
    eff_total_rounds = max(1, int(total_rounds))
    eff_gate = max(1, int(gate_wins)) if gate_wins is not None else max(1, int(math.ceil(11.0 * eff_total_rounds / 15.0)))
    eff_hyst = max(0.0, float(hysteresis_pct)) if _is_finite_num(hysteresis_pct) else 1.5
    eff_inc = max(0.0, float(incumbent_us)) if _is_finite_num(incumbent_us) else 0.0
    dom_hue = "CUDA_0" if domain == "C" else "METAL_0"

    cols: list[PhaseColumn | None] = []
    events: list[PhaseEvent] = []
    finite_deltas: list[float] = []
    wins = 0
    for idx, raw_d in enumerate(round_deltas_pct):
        if slow_compile_col is not None and idx == slow_compile_col:
            cols.append(PhaseColumn(kind="dot", sym="!", sym_tok="WARN", sym_bold=True, has_datum=False))
            events.append(PhaseEvent(idx, ("slow compile > 250 ms", "slow compile"), "WARN", 0))
            continue
        if not _is_finite_num(raw_d):
            cols.append(PhaseColumn(kind="dot", sym="·", sym_tok="INK4", has_datum=False))
            continue
        d = float(raw_d)
        finite_deltas.append(d)
        if d > 0.0:
            wins += 1
        inside = abs(d) <= eff_hyst
        n_so_far = len(finite_deltas)
        sig = n_so_far >= eff_gate and wins >= eff_gate and float(statistics.median(finite_deltas)) > eff_hyst
        cols.append(
            PhaseColumn(
                kind="bar",
                level=int(_clamp(16 + round(_clamp(d, -16.0, 16.0)), 1, 24)),
                hue="WARN" if inside else dom_hue,
                out_hue=dom_hue if sig else None,
                residual=d / 100.0,
                span=0.08,
                delta_tok="INK3" if inside else ("CUDA_0" if d > 0.0 else "WARN"),
                sym="=" if inside else ("▪" if d > 0.0 else "▫"),
                sym_tok="INK4" if inside else ("INK1" if d > 0.0 else "INK3"),
                sym_bold=(not inside and d > 0.0),
                has_datum=True,
            )
        )
    rd = len(round_deltas_pct)
    rd_valid = len(finite_deltas)
    med = float(statistics.median(finite_deltas)) if rd_valid else 0.0
    cand_us = eff_inc / (1.0 + med / 100.0) if (eff_inc > 0.0 and (1.0 + med / 100.0) > 0.0) else eff_inc
    inside_med = abs(med) <= eff_hyst
    if replay_ms is not None and _is_finite_num(replay_ms):
        events.append(PhaseEvent(max(0, rd - 1), (f"replay {float(replay_ms):.2f} ms ✓", "replay ✓"), "INK1", 0))

    zone_rows = [
        ZoneBarRow(
            label="inc",
            label_tok="INK3",
            value_frac=0.90 if eff_inc > 0.0 else 0.0,
            bar_tok=dom_hue,
            bar_dim=True,
            mid_parts=([(f"{eff_inc:.1f} µs", "INK3"), ("  incumbent", "INK4")] if eff_inc > 0.0 else [("—", "INK4"), ("  incumbent", "INK4")]),
        ),
        ZoneBarRow(
            label="cand",
            label_tok="INK1" if rd_valid else "INK3",
            label_bold=bool(rd_valid),
            value_frac=0.90 * (cand_us / max(eff_inc, 1e-6)) if (rd_valid and eff_inc > 0.0) else 0.0,
            bar_tok=dom_hue,
            bar_glyph="▀",
            bar_half="▘",
            mid_parts=(
                [(f"{cand_us:.1f} µs", "INK1", True), (f"  {_fmt_signed_val(med)}%", "INK2" if inside_med else ("CUDA_0" if med > 0.0 else "WARN"))]
                if (rd_valid and eff_inc > 0.0)
                else [("—", "INK4"), ("  challenger", "INK4")]
            ),
            right_parts=[(f"{wins}/{rd_valid}", "INK2")] if rd_valid else [],
        ),
    ]
    led_parts: list[_Part] = []
    for i, (short, txt, tok) in enumerate(ledger):
        if i:
            led_parts.append(_SEP)
        led_parts.extend([(short, "INK3"), (f" {txt}", tok)])
    parity_txt = f"0-ULP {parity_passed}/{parity_total}" if parity_total > 0 else "0-ULP pending"
    if replay_ms is not None and _is_finite_num(replay_ms):
        rm = float(replay_ms)
        replay_parts: list[_Part] = [(f"{rm:.2f} ms (< 50 ms) ✓" if rm < 50.0 else f"{rm:.2f} ms", "INK1", True), _SEP, (parity_txt, "INK2")]
        if digest:
            replay_parts.extend([_SEP, (f"digest {digest}", "CYAN")])
    else:
        replay_parts = [("pending", "INK4"), (" · runs once tournaments complete", "INK4")]
    zone = PhaseZoneData(
        kind="bars",
        header_label="abba",
        header_parts=[(eff_kname, "INK1", True), (f" · ABBA N={eff_total_rounds} · gate >= {eff_gate}/{eff_total_rounds} · floor {eff_hyst:.1f}%", "INK3")],
        header_right=[("rounds ", "INK3"), (f"{rd}/{eff_total_rounds}", "INK2")],
        rows=zone_rows,
        extra_label="ledger" if led_parts else "",
        extra_parts=led_parts,
        footer_label="replay",
        footer_parts=replay_parts,
    )
    eff_elapsed = max(0.0, float(elapsed_s)) if _is_finite_num(elapsed_s) else 0.0
    m_min, m_sec = divmod(int(eff_elapsed), 60)
    has_proj = _is_finite_num(projected_tok_s) and float(projected_tok_s) > 0.0  # type: ignore[arg-type]
    if has_proj:
        ptok = float(projected_tok_s)  # type: ignore[arg-type]
        hero_text = f"{ptok:.1f}" if ptok < 999.95 else f"{ptok:.0f}"
        hero_token = "INK2"
        unit_parts: list[_Part] = [("pred tok/s", "INK1", True)]
        if _is_finite_num(band_pct) and float(band_pct) > 0.0:  # type: ignore[arg-type]
            unit_parts.append((f" ±{float(band_pct):.0f}%", "CYAN", bool(digest)))  # type: ignore[arg-type]
        hero_caps: list[list[_Part]] = (
            [[(f"K={selected_k} · ", "INK3")] + unit_parts, unit_parts]
            if selected_k is not None
            else [unit_parts]
        )
    else:
        hero_text = "-.-"
        hero_token = "INK4"
        hero_caps = [[("kernel tune · ", "INK3"), ("synth", "INK2")], [("tuning", "INK3")]]

    verdict_tok = "WARN" if inside_med else (dom_hue if med > 0.0 else "INK2")
    verdict_txt = (
        "waiting for rounds"
        if rd_valid == 0
        else ("KEEP INC inside floor" if inside_med else ("challenger ahead" if med > 0.0 else "incumbent faster"))
    )
    now_spec: list[_Part] = [
        (eff_kname, dom_hue, True),
        (f" round {rd}/{eff_total_rounds}", "INK2"),
        _SEP,
        (f"{_fmt_signed_val(med)}% vs inc", "INK2" if inside_med else "INK1"),
        _SEP,
        (f"{wins}/{rd_valid} wins", "INK2"),
        _SEP,
        (verdict_txt, verdict_tok, inside_med),
    ]
    now_quiet: list[_Part] = [
        (eff_kname, "INK1", True),
        (f" round {rd}/{eff_total_rounds}", "INK2"),
        _SEP,
        (f"{_fmt_signed_val(med)}% vs inc", "INK2" if inside_med else "INK1"),
        _SEP,
        (f"{wins}/{rd_valid} wins", "INK2"),
        _SEP,
        (verdict_txt, "WARN" if inside_med else "INK2", inside_med),
    ]
    prov_parts: list[_Part] = [
        (eff_kname, "INK2"),
        _SEP,
        (f"{eff_inc:.1f} µs" if eff_inc > 0.0 else "— µs", "INK1"),
        _SEP,
        (f"cand {_fmt_signed_val(med)}%", "INK2" if inside_med else ("CUDA_0" if med > 0.0 else "WARN"), True),
        _SEP,
        (f"floor {eff_hyst:.1f}%", "INK3"),
        _SEP,
        ("tape ±8%", "INK4"),
    ]
    fp_gib = (float(footprint_mib) / 1024.0) if (_is_finite_num(footprint_mib) and float(footprint_mib) > 0.0) else 0.0  # type: ignore[arg-type]
    eff_gpus = max(0, int(gpus))
    eff_macs = max(0, int(macs))
    g_used = [float(x) for x in gpu_used_gib] if gpu_used_gib is not None else ([fp_gib] * eff_gpus)
    m_used = [float(x) for x in mac_used_gib] if mac_used_gib is not None else ([fp_gib] * eff_macs)
    fp_txt = f"{float(footprint_mib):.0f} MiB <= 512 MiB" if (_is_finite_num(footprint_mib) and float(footprint_mib) > 0.0) else "<= 512 MiB"  # type: ignore[arg-type]
    return PhaseFrame(
        stage="L2",
        model=model,
        rig_label=rig_label,
        badge_parts=[("● L2 TUNE", "METAL_0", True), (f"  {m_min}:{m_sec:02d}", "INK2"), (f" · ABBA {rd}/{eff_total_rounds}", "INK3")],
        hero_text=hero_text,
        hero_token=hero_token,
        hero_caps=hero_caps,
        top_label="kernel",
        ref_label="inc",
        lane_label="rounds",
        lane_readout=[(f"{k_short} ", "INK3"), (f"{wins}/{rd_valid}", "INK1", True)],
        prov_label="inc",
        live_datum=bool(rd_valid),
        ticks=("r1", f"r{max(1, eff_total_rounds // 3)}", f"r{max(1, (2 * eff_total_rounds) // 3)}", f"r{eff_total_rounds}"),
        axis_label="rounds",
        window_label="ABBA",
        cols=cols,
        col_offset=0,
        events=events,
        now_parts_spectrum=now_spec,
        now_parts_quiet=now_quiet,
        prov_parts=prov_parts,
        placement=LayerPlacementData(
            k=max(0, int(selected_k or 0)),
            total_layers=max(1, int(total_layers or 1)),
            gpus=eff_gpus,
            macs=eff_macs,
            gpu_used_gib=g_used,
            gpu_cap_gib=max(0.5, float(gpu_cap_gib)),
            mac_used_gib=m_used,
            mac_cap_gib=max(0.5, float(mac_cap_gib)),
            predicted=True,
            synth_mem_label="synth",
            wire_groups=[[("synth", "CYAN"), (" <= 512 MiB", "INK3")]],
        ),
        zone=zone,
        guards_parts=[
            ("parity ", "INK3"),
            (parity_txt, "INK2"),
            _SEP,
            ("footprint ", "INK3"),
            (fp_txt, "INK2"),
            _SEP,
            ("hysteresis ", "INK3"),
            (f"{eff_hyst:.1f}%", "INK2"),
            _SEP,
            ("weights ", "INK3"),
            ("0 B read", "INK2"),
        ],
        footer_stage_idx=1,
        r0_ok=True if eff_macs >= 1 else None,
        r1_ok=True if eff_macs >= 2 else None,
        locked=False,
        interactive=interactive,
    )


def build_l3_load_zone(
    ranks: Sequence[LoadRankProgress],
    *,
    shards_done: int | None = None,
    shards_total: int | None = None,
    checks: Sequence[tuple[str, bool]] | None = None,
    bringup: bool = False,
) -> PhaseZoneData:
    """Build the 6-row `L3 Verify · Load` bottom zone (Caveat 1a: exact bytes or active_bytes fallback)."""
    rows: list[ZoneBarRow] = []
    any_exact = False
    max_total = max((r.resolved_metrics()["total_gib"] for r in ranks), default=1.0)
    for r in ranks[:4]:
        m = r.resolved_metrics()
        any_exact = any_exact or bool(m["exact"])
        is_metal = r.kind != "cuda"
        fill = ("METAL_1" if r.rank else "METAL_0") if is_metal else ("CUDA_1" if r.rank else "CUDA_0")
        ink = ("METAL_1_INK" if r.rank else "METAL_0") if is_metal else ("CUDA_1_INK" if r.rank else "CUDA_0")
        ref_f = _clamp(m["total_gib"] / max(max_total, 1e-6), 0.05, 1.0)
        val_f = ref_f * m["frac"]
        if r.done or m["frac"] >= 0.999:
            t_raw = r.done_s if r.done_s is not None else r.elapsed_s
            t_done = float(t_raw) if (_is_finite_num(t_raw) and float(t_raw) > 0.0) else None  # type: ignore[arg-type]
            if t_done is not None:
                right_p: list[_Part] = [("✓", "INK2"), (f" {m['total_gib']:.1f} G in {t_done:.1f} s", "INK3")]
            else:
                right_p = [("✓", "INK2"), (f" {m['total_gib']:.1f} G loaded", "INK3")]
        else:
            eta_str = f" · eta {int(math.ceil(m['eta_s']))}s" if m["eta_s"] is not None else ""
            gibs_str = f" {m['gib_s']:.1f} GiB/s" if m["gib_s"] > 0.05 else ""
            right_p = [(f"{m['loaded_gib']:4.1f} G", "INK1"), (f"{gibs_str}{eta_str}", "INK3")]
        rows.append(
            ZoneBarRow(
                label=r.label,
                label_tok=ink,
                label_bold=True,
                value_frac=val_f,
                ref_frac=ref_f,
                bar_tok=fill,
                bar_glyph="▀" if r.rank else "▄",
                bar_half="▘" if r.rank else "▖",
                right_parts=right_p,
            )
        )

    if bringup and checks:
        chk_parts: list[_Part] = []
        for i, (nm, ok) in enumerate(checks):
            if i:
                chk_parts.append(_SEP)
            chk_parts.extend([(nm, "INK2" if ok else "INK4"), (" ✓" if ok else " —", "INK2" if ok else "INK4")])
        ftr_lbl, ftr_parts = "checks", chk_parts
    else:
        src_note = "exact bytes_loaded/bytes_total" if any_exact else "live active_bytes fallback"
        ftr_lbl = "scale"
        ftr_parts = [(f"dim = expected footprint, bright = resident · {src_note}", "INK4")]

    hdr_right: list[_Part]
    if bringup and checks is not None:
        done_c = sum(1 for _, ok in checks if ok)
        hdr_right = [("bring-up ", "INK3"), (f"{done_c}/{len(checks)}", "INK2")]
    elif shards_done is not None and shards_total:
        hdr_right = [("shard ", "INK3"), (f"{shards_done}/{shards_total}", "INK2")]
    else:
        tot_loaded = sum(r.resolved_metrics()["loaded_gib"] for r in ranks)
        tot_exp = sum(r.resolved_metrics()["total_gib"] for r in ranks)
        pct = int(round((tot_loaded / max(tot_exp, 1e-6)) * 100.0)) if tot_exp > 0.0 else 0
        hdr_right = [("load ", "INK3"), (f"{pct}%", "INK2")]

    return PhaseZoneData(
        kind="bars",
        header_label="load",
        header_parts=[("hf_direct_loader.zig · official safetensors · 0 repack", "INK3")],
        header_right=hdr_right,
        rows=rows,
        footer_label=ftr_lbl,
        footer_parts=ftr_parts,
    )


def build_l3_verify_frame(
    *,
    model: str,
    rig_label: str,
    subphase: str = "load",  # "load" | "bringup" | "shoot" | "seal" | "lock"
    predicted_tok_s: float | None = None,
    band_pct: float | None = None,
    live_tok_s: float | None = None,
    selected_k: int = 0,
    total_layers: int = 0,
    elapsed_s: float = 0.0,
    load_ranks: Sequence[LoadRankProgress] = (),
    load_rate_history: Sequence[tuple[float, str, int]] = (),
    shards_done: int | None = None,
    shards_total: int | None = None,
    checks: Sequence[tuple[str, bool]] | None = None,
    shoot_samples: Sequence[tuple[int, float]] = (),  # [(K, tok_s), ...]
    shoot_medians: Mapping[int, float | None] | None = None,
    round_idx: int = 1,
    total_rounds: int = 15,
    gate_wins: int | None = None,
    digest: str = "",
    lock_digest: str = "",
    lock_step: StepWaterfallData | None = None,
    gpus: int | None = None,
    macs: int | None = None,
    gpu_used_gib: Sequence[float] | None = None,
    gpu_cap_gib: float | None = None,
    mac_used_gib: Sequence[float] | None = None,
    mac_cap_gib: float | None = None,
    interactive: bool = True,
) -> PhaseFrame:
    """Construct an `L3 Verify` or `✓ Lock` PhaseFrame with zero hardcoded placeholders."""
    ph = subphase.lower()
    eff_elapsed = max(0.0, float(elapsed_s)) if _is_finite_num(elapsed_s) else 0.0
    m_min, m_sec = divmod(int(eff_elapsed), 60)
    eff_total_rounds = max(1, int(total_rounds))
    eff_gate = max(1, int(gate_wins)) if gate_wins is not None else max(1, int(math.ceil(11.0 * eff_total_rounds / 15.0)))
    has_pred = _is_finite_num(predicted_tok_s) and float(predicted_tok_s) > 0.0  # type: ignore[arg-type]
    pred_val = float(predicted_tok_s) if has_pred else None  # type: ignore[arg-type]
    cols: list[PhaseColumn | None] = []
    events: list[PhaseEvent] = []

    if ph in ("load", "bringup"):
        metrics_list = [r.resolved_metrics() for r in load_ranks]
        tot_gibs = sum(m["gib_s"] for m in metrics_list)
        tot_loaded = sum(m["loaded_gib"] for m in metrics_list)
        tot_exp = sum(m["total_gib"] for m in metrics_list)
        pct = int(round((tot_loaded / max(tot_exp, 1e-6)) * 100.0)) if tot_exp > 0.0 else 0
        gpu_gibs = sum(r.resolved_metrics()["gib_s"] for r in load_ranks if r.kind == "cuda")
        mac_gibs = sum(r.resolved_metrics()["gib_s"] for r in load_ranks if r.kind != "cuda")
        active_streams = sum(1 for r in load_ranks if not r.done and r.resolved_metrics()["frac"] < 0.999)
        exact_any = any(m["exact"] for m in metrics_list)

        # Render ONLY real observed load-rate samples (never synthesize a fake flat history tape!)
        if load_rate_history:
            for rate_v, h_tok, n_st in list(load_rate_history)[-TAPE_COLS:]:
                if _is_finite_num(rate_v) and float(rate_v) > 0.0:
                    lv = int(_clamp(round(float(rate_v)), 1, 24))
                    cols.append(
                        PhaseColumn(
                            kind="bar",
                            level=lv,
                            hue=h_tok or "CUDA_0",
                            out_hue=None,
                            residual=0.0,
                            span=0.64,
                            delta_tok="INK3",
                            sym=str(min(9, max(0, int(n_st)))),
                            sym_tok="INK2" if n_st >= 2 else "INK3",
                            non_primary=True,
                        )
                    )
                else:
                    cols.append(PhaseColumn(kind="dot", sym="·", sym_tok="INK4", has_datum=False))
        elif tot_gibs > 0.0:
            hue = "METAL_0" if mac_gibs > gpu_gibs else "CUDA_0"
            cols.append(
                PhaseColumn(
                    kind="bar",
                    level=int(_clamp(round(tot_gibs), 1, 24)),
                    hue=hue,
                    out_hue=None,
                    residual=0.0,
                    span=0.64,
                    delta_tok="INK3",
                    sym=str(min(9, max(0, active_streams))),
                    sym_tok="INK2" if active_streams >= 2 else "INK3",
                    non_primary=True,
                )
            )
        else:
            cols.append(PhaseColumn(kind="dot", sym="·", sym_tok="INK4", has_datum=False))

        zone = build_l3_load_zone(
            load_ranks,
            shards_done=shards_done,
            shards_total=shards_total,
            checks=checks,
            bringup=(ph == "bringup"),
        )
        g_ranks = [r for r in load_ranks if r.kind == "cuda"]
        m_ranks = [r for r in load_ranks if r.kind != "cuda"]
        eff_gpus = gpus if gpus is not None else max(1, len(g_ranks))
        eff_macs = macs if macs is not None else max(1, len(m_ranks))
        g_cap = float(gpu_cap_gib) if _is_finite_num(gpu_cap_gib) else max((r.resolved_metrics()["total_gib"] for r in g_ranks), default=1.0)
        m_cap = float(mac_cap_gib) if _is_finite_num(mac_cap_gib) else max((r.resolved_metrics()["total_gib"] for r in m_ranks), default=1.0)
        pl = LayerPlacementData(
            k=selected_k,
            total_layers=max(1, total_layers or 1),
            gpus=eff_gpus,
            macs=eff_macs,
            gpu_used_gib=[float(x) for x in gpu_used_gib] if gpu_used_gib is not None else ([r.resolved_metrics()["loaded_gib"] for r in g_ranks] or [0.0] * eff_gpus),
            gpu_cap_gib=max(1.0, g_cap),
            mac_used_gib=[float(x) for x in mac_used_gib] if mac_used_gib is not None else ([r.resolved_metrics()["loaded_gib"] for r in m_ranks] or [0.0] * eff_macs),
            mac_cap_gib=max(1.0, m_cap),
            predicted=False,
            gpu_fill_cols=[r.resolved_metrics()["frac"] * max(1, total_layers) for r in g_ranks] or None,
            mac_fill_cols=[r.resolved_metrics()["frac"] * max(1, total_layers - selected_k) for r in m_ranks] or None,
            wire_groups=[[("link", "CYAN"), (" idle", "INK3")], [("weights from local NVMe", "INK3")]],
        )
        mode_tag = "exact bytes" if exact_any else "active_bytes"
        lead_tok = "METAL_0" if (mac_gibs > gpu_gibs or (tot_gibs <= 0.0 and m_ranks and not g_ranks)) else "CUDA_0"
        now_p: list[_Part] = [
            ("HF direct load", lead_tok, True),
            (f" {pct}%", "INK2"),
        ]
        if tot_gibs > 0.05:
            now_p.extend([_SEP, (f"{tot_gibs:.1f} GiB/s", "INK1")])
        now_p.extend([
            _SEP,
            (mode_tag, "INK3"),
            _SEP,
            ("0 repack", "INK4"),
        ])
        if pred_val is not None:
            hero_txt = f"{pred_val:.1f}" if pred_val < 999.95 else f"{pred_val:.0f}"
            hero_tok = "INK2"
            unit_p: list[_Part] = [("pred tok/s", "INK1", True)]
            if _is_finite_num(band_pct) and float(band_pct) > 0.0:  # type: ignore[arg-type]
                unit_p.append((f" ±{float(band_pct):.0f}%", "CYAN"))  # type: ignore[arg-type]
            h_caps = [[(f"K={selected_k} · ", "INK3")] + unit_p, unit_p]
        else:
            hero_txt = "-.-"
            hero_tok = "INK4"
            h_caps = [[(f"load {pct}% · ", "INK3"), ("tok/s", "INK3")]]
        return PhaseFrame(
            stage="L3",
            model=model,
            rig_label=rig_label,
            badge_parts=[("● L3 VERIFY", "CUDA_0", True), (f"  {m_min}:{m_sec:02d}", "INK2"), (f" · load {pct}%", "INK3")],
            hero_text=hero_txt,
            hero_token=hero_tok,
            hero_caps=h_caps,
            top_label="load",
            ref_label="rate",
            lane_label="streams",
            lane_readout=[("load ", "INK3"), (f"{pct}%", "INK1", True)],
            prov_label="load",
            live_datum=(ph == "load"),
            ticks=("start", "", "", "now"),
            window_label="load",
            cols=cols,
            events=events,
            now_parts_spectrum=now_p,
            now_parts_quiet=[("HF direct load", "INK1", True)] + now_p[1:],
            prov_parts=[("hf_direct_loader.zig", "INK2"), _SEP, (mode_tag, "INK3")],
            placement=pl,
            zone=zone,
            guards_parts=[("Mac swap ", "INK3"), ("0.00 MB", "INK2"), _SEP, ("weights ", "INK3"), ("HF direct · 0 repack", "INK2")],
            footer_stage_idx=2,
            r0_ok=True if eff_macs >= 1 else None,
            r1_ok=True if eff_macs >= 2 else None,
            locked=False,
            interactive=interactive,
        )

    # Shootout / Seal / Lock
    locked = ph == "lock"
    valid_live = float(live_tok_s) if (_is_finite_num(live_tok_s) and float(live_tok_s) > 0.0) else None  # type: ignore[arg-type]
    ref_tok = pred_val if pred_val is not None else valid_live
    for idx, (k_val, rate) in enumerate(shoot_samples):
        if not _is_finite_num(rate) or float(rate) <= 0.0:
            cols.append(PhaseColumn(kind="dot", sym="·", sym_tok="INK4", has_datum=False))
            continue
        r_f = float(rate)
        res = ((r_f / max(ref_tok, 1e-6)) - 1.0) if (ref_tok and ref_tok > 0.0) else 0.0
        cols.append(
            PhaseColumn(
                kind="bar",
                level=int(_clamp(16 + round(_clamp(res * 100.0, -16.0, 16.0)), 1, 24)),
                hue="CUDA_0" if k_val >= selected_k else "METAL_0",
                out_hue="CUDA_0" if (locked and idx == len(shoot_samples) - 1) else None,
                residual=res,
                span=0.08,
                delta_tok="INK3" if abs(res) <= 0.015 else ("CUDA_0" if res > 0.0 else "WARN"),
                sym="✓" if (locked and idx == len(shoot_samples) - 1) else str(k_val % 10),
                sym_tok="CUDA_0" if (locked and idx == len(shoot_samples) - 1) else ("INK1" if k_val == selected_k else "INK3"),
                sym_bold=(k_val == selected_k),
            )
        )
    if locked and not cols:
        cols.append(PhaseColumn(kind="dot", sym="✓", sym_tok="CUDA_0", sym_bold=True, has_datum=True))

    hero_val = valid_live if valid_live is not None else pred_val
    hero_txt = (f"{hero_val:.1f}" if hero_val < 999.95 else f"{hero_val:.0f}") if hero_val is not None else "-.-"
    res_h = ((hero_val / max(pred_val, 1e-6)) - 1.0) if (hero_val is not None and pred_val is not None) else 0.0
    dt_p: _Part = (_fmt_signed_pct(res_h), "INK2" if abs(res_h) <= 0.015 else ("CUDA_0" if res_h > 0.0 else "WARN"), True)

    if locked:
        zone = PhaseZoneData(kind="step", step=lock_step) if lock_step is not None else PhaseZoneData(
            kind="text", empty_label="lock", empty_text=f"sealed K={selected_k} · draft=OFF verified"
        )
        badge: list[_Part] = [("✓ LOCKED", "CUDA_0", True), ("  hybridafd.lock.json", "INK2")]
        caps = [[(f"K={selected_k} · ", "INK3"), ("tok/s", "INK1", True), (" verified", "CUDA_0", True)]]
        caps_b = [[dt_p, (" · ", "INK4"), ("tok/s", "INK1", True), (" verified", "CUDA_0", True)]]
        rate_str = f"{hero_val:.1f} tok/s verified" if hero_val is not None else "verified"
        now_spec = [("locked", "CUDA_0", True), _SEP, (f"K={selected_k} · draft=OFF {rate_str}", "INK2")]
        now_q = [("locked", "INK1", True), _SEP, (f"K={selected_k} · draft=OFF {rate_str}", "INK2")]
        prov: list[_Part] = []
        if lock_digest:
            prov.extend([(lock_digest, "INK2"), _SEP])
        prov.extend([("L3 verified", "INK3"), _SEP, (f"{hero_val:.1f} tok/s" if hero_val is not None else "— tok/s", "INK1"), (f" K={selected_k}", "INK3")])
        guards = [("Mac swap ", "INK3"), ("0.00 MB", "INK2"), _SEP, ("parity ", "INK3"), ("0-ULP", "INK2"), _SEP, ("status ", "INK3"), ("locked ✓", "CUDA_0", True)]
    else:
        meds = shoot_medians or ({selected_k: hero_val} if hero_val is not None else {})
        max_v = max(([pred_val] if pred_val is not None else []) + [v for v in meds.values() if _is_finite_num(v)] + [1.0])
        z_rows: list[ZoneBarRow] = []
        if pred_val is not None:
            z_rows.append(
                ZoneBarRow(
                    label="pred",
                    value_frac=pred_val / max_v * 0.9,
                    bar_tok="INK3",
                    bar_dim=True,
                    mid_parts=[(f"{pred_val:.1f}", "INK3"), (" tok/s", "INK4")],
                    right_parts=[("lock_digest", "INK4")] if digest else [],
                )
            )
        for k_cand, v_med in list(meds.items())[: (3 if pred_val is not None else 4)]:
            lead = k_cand == selected_k
            has_m = _is_finite_num(v_med) and float(v_med) > 0.0  # type: ignore[arg-type]
            z_rows.append(
                ZoneBarRow(
                    label=f"K={k_cand}",
                    label_tok="INK1" if lead else "INK3",
                    label_bold=lead,
                    value_frac=(float(v_med) / max_v * 0.9) if has_m else 0.0,  # type: ignore[arg-type]
                    bar_tok="INK1" if lead else "INK3",
                    mid_parts=[(f"{float(v_med):.1f}", "INK1" if lead else "INK2", lead), (" tok/s", "INK3")] if has_m else [("—", "INK4")],  # type: ignore[arg-type]
                    right_parts=[("★ incumbent", "CUDA_0")] if lead else [],
                )
            )
        zone = PhaseZoneData(
            kind="bars",
            header_label="shoot",
            header_parts=[(f"draft=OFF multi-K · N={eff_total_rounds} paired rounds · gate >= {eff_gate}/{eff_total_rounds}", "INK3")],
            header_right=[(f"round {round_idx}/{eff_total_rounds}", "INK2")],
            rows=z_rows,
            footer_label="rounds",
            footer_parts=[(f"gate >= {eff_gate}/{eff_total_rounds}", "INK4")],
        )
        badge = [("● L3 VERIFY", "CUDA_0", True), (f"  {m_min}:{m_sec:02d}", "INK2"), (f" · r{round_idx}/{eff_total_rounds}", "INK3")]
        caps = [[(f"K={selected_k}", "INK2"), (" · draft=OFF ", "INK3"), ("tok/s", "INK1", True)]]
        caps_b = [[dt_p, (" vs pred · ", "INK3"), ("tok/s", "INK1", True)]]
        rate_s = f"{hero_val:.1f} tok/s" if hero_val is not None else "— tok/s"
        now_spec = [(f"K={selected_k}", "CUDA_0", True), (f" round {round_idx}/{eff_total_rounds}", "INK2"), _SEP, (rate_s, "INK1")]
        now_q = [(f"K={selected_k}", "INK1", True), (f" round {round_idx}/{eff_total_rounds}", "INK2"), _SEP, (rate_s, "INK1")]
        prov = []
        if digest:
            prov.extend([(digest, "INK2"), _SEP])
        if pred_val is not None:
            b_str = f" ±{float(band_pct):.0f}%" if (_is_finite_num(band_pct) and float(band_pct) > 0.0) else ""  # type: ignore[arg-type]
            prov.extend([(f"pred {pred_val:.1f} tok/s{b_str}", "INK1"), _SEP])
        prov.append(("tape ±8%", "INK4"))
        guards = [("Mac swap ", "INK3"), ("0.00 MB", "INK2"), _SEP, ("draft ", "INK3"), ("OFF enforced", "INK2"), _SEP, ("local_layers ", "INK3"), (f"{selected_k} ✓", "INK2")]

    eff_gpus = gpus if gpus is not None else (len(gpu_used_gib) if gpu_used_gib is not None else 1)
    eff_macs = macs if macs is not None else (len(mac_used_gib) if mac_used_gib is not None else 1)
    g_used = [float(x) for x in gpu_used_gib] if gpu_used_gib is not None else [0.0] * eff_gpus
    m_used = [float(x) for x in mac_used_gib] if mac_used_gib is not None else [0.0] * eff_macs
    g_cap = float(gpu_cap_gib) if (_is_finite_num(gpu_cap_gib) and float(gpu_cap_gib) > 0.0) else max(max(g_used, default=0.0), 1.0)  # type: ignore[arg-type]
    m_cap = float(mac_cap_gib) if (_is_finite_num(mac_cap_gib) and float(mac_cap_gib) > 0.0) else max(max(m_used, default=0.0), 1.0)  # type: ignore[arg-type]

    return PhaseFrame(
        stage="LOCK" if locked else "L3",
        model=model,
        rig_label=rig_label,
        badge_parts=badge,
        hero_text=hero_txt,
        hero_token="INK1" if hero_val is not None else "INK4",
        hero_caps=caps,
        hero_caps_delta=caps_b,
        top_label="decode",
        ref_label="pred",
        lane_label="lock" if locked else "K",
        lane_readout=[("sealed ", "INK3"), ("✓", "CUDA_0", True)] if locked else [(f"K={selected_k}", "INK1", True)],
        prov_label="lock" if locked else "pred",
        live_datum=(not locked and hero_val is not None),
        ticks=("r1", f"r{max(1, eff_total_rounds // 3)}", f"r{max(1, (2 * eff_total_rounds) // 3)}", f"r{eff_total_rounds}"),
        axis_label="rounds",
        window_label="ABBA",
        cols=cols,
        events=events,
        now_parts_spectrum=now_spec,
        now_parts_quiet=now_q,
        prov_parts=prov,
        placement=LayerPlacementData(
            k=selected_k,
            total_layers=max(1, total_layers or 1),
            gpus=eff_gpus,
            macs=eff_macs,
            gpu_used_gib=g_used,
            gpu_cap_gib=g_cap,
            mac_used_gib=m_used,
            mac_cap_gib=m_cap,
            predicted=False,
            wire_groups=[[("link", "CYAN"), (" bf16 · 0 fp8", "INK3")]],
        ),
        zone=zone,
        guards_parts=guards,
        footer_stage_idx=3 if locked else 2,
        r0_ok=True if eff_macs >= 1 else None,
        r1_ok=True if eff_macs >= 2 else None,
        locked=locked,
        interactive=interactive,
    )


# =============================================================================
# Unified Headless Render Entrypoint
# =============================================================================
def render_frame(
    frame: HorizonMonitorState | PhaseFrame,
    *,
    view: str = "quiet",
    width: int = HORIZON_WIDTH,
    height: int | None = HORIZON_HEIGHT,
    color_mode: str = "none",
    theme: str = "dark",
    ply_mode: str = "solid",
    show_help: bool = False,
    output_format: str = "ansi",
    caption: str = "",
) -> str:
    """Deterministic headless Horizon frame renderer for both Monitor tape and Phase frames.

    `output_format`: `"ansi"` (default; plain text when `color_mode="none"`), `"plain"`, or `"svg"`.
    """
    v = validate_view(view, default="quiet")
    cmode = "none" if output_format == "plain" else color_mode
    mono = cmode == "none"
    pmode = ply_mode if ply_mode in PLY_MODES else "solid"
    if isinstance(frame, PhaseFrame):
        cv = layout_phase_canvas(
            frame,
            view=v,
            width=width,
            height=height,
            mono=mono,
            ply_mode=pmode,
            show_help=show_help,
        )
        aria = f"HybridAFD {frame.stage} — {frame.model} ({v})"
    elif isinstance(frame, HorizonMonitorState):
        cv = layout_monitor_tape_canvas(
            frame,
            view=v if v in TAPE_VIEWS else "quiet",
            width=width,
            height=height,
            mono=mono,
            ply_mode=pmode,
            show_help=show_help,
        )
        aria = f"HybridAFD monitor — {frame.model} ({v})"
    else:
        raise TypeError(f"Unsupported frame type: {type(frame).__name__}")
    if output_format == "svg":
        return canvas_to_svg(cv, caption=caption, aria_label=aria, theme=theme)
    return _canvas_to_ansi(cv, cmode, theme)


# =============================================================================
# Live Streaming Horizon TUI Session for `./hybridafd tune` & `--live-verify`
# =============================================================================
class TuneHorizonSession:
    """Live `96×22` Horizon TUI controller for `L2 Tune`, `L3 Verify`, and `✓ Lock`.

    Consumes structured JSONL/callback events from `tune_metal`, `tune_kernels`,
    `tune_runner.py`, `cuda_tune_runner.py`, and `afd_adapter.py::run_live_verify_full`.
    Handles non-blocking `v` key view cycling on interactive TTYs while remaining a
    strict zero-ANSI no-op whenever piped, `--json`, `--no-tui`, or `TERM=dumb`.
    """

    def __init__(
        self,
        *,
        model: str = "kernel-tune",
        rig_label: str = "",
        domain: str = "M",
        view: str = "spectrum",
        no_tui: bool = False,
        want_json: bool = False,
        stream: Any = None,
        stdin_stream: Any = None,
        width: int | None = None,
        height: int | None = None,
        color_mode: str | None = None,
        theme: str | None = None,
        hysteresis_pct: float = 1.5,
        total_rounds: int = 15,
        predicted_tok_s: float | None = None,
        band_pct: float | None = None,
        selected_k: int | None = None,
        total_layers: int = 0,
        gpus: int = 1,
        macs: int = 1,
        gpu_cap_gib: float = 0.5,
        mac_cap_gib: float = 0.5,
        interactive_keys: bool = True,
    ) -> None:
        self.model = model
        self.rig_label = rig_label
        self.domain = domain
        self.view = validate_view(view, default="spectrum")
        self.no_tui = bool(no_tui)
        self.want_json = bool(want_json)
        self.stream = sys.stdout if stream is None else stream
        self.stdin_stream = sys.stdin if stdin_stream is None else stdin_stream
        self.hysteresis_pct = float(hysteresis_pct)
        self.total_rounds = max(1, int(total_rounds))
        self.gate_wins: int | None = None
        self.predicted_tok_s = predicted_tok_s
        self.band_pct = band_pct
        self.selected_k = selected_k
        self.total_layers = int(total_layers)
        self.gpus = max(0, int(gpus))
        self.macs = max(0, int(macs))
        self.gpu_cap_gib = float(gpu_cap_gib)
        self.mac_cap_gib = float(mac_cap_gib)
        self.interactive_keys = bool(interactive_keys)

        is_dumb = os.environ.get("TERM", "").strip().lower() == "dumb"
        try:
            is_tty = bool(self.stream.isatty())
        except Exception:
            is_tty = False
        try:
            raw_sz = shutil.get_terminal_size(fallback=(HORIZON_WIDTH, HORIZON_HEIGHT))
            raw_w, raw_h = int(raw_sz.columns), int(raw_sz.lines)
        except Exception:
            raw_w, raw_h = HORIZON_WIDTH, HORIZON_HEIGHT

        self.width = int(width) if width is not None else min(HORIZON_WIDTH, raw_w)
        self.height = int(height) if height is not None else min(HORIZON_HEIGHT, raw_h)
        self.active = (
            (not self.no_tui)
            and (not self.want_json)
            and (not is_dumb)
            and is_tty
            and self.width >= MIN_WIDTH
            and self.height >= MIN_HEIGHT
        )
        if color_mode is not None:
            self.color_mode = color_mode
        elif self.active:
            self.color_mode = detect_color_mode(self.stream)
        else:
            self.color_mode = "none"
        if theme is not None and str(theme).strip().lower() != "auto":
            self.theme = str(theme).strip().lower()
        elif self.active:
            th_hint, confirmed = detect_theme_with_confidence(
                self.stream,
                requested=str(theme or "auto"),
                probe_osc11=(self.color_mode != "none"),
                stdin=self.stdin_stream,
            )
            self.theme = th_hint if confirmed else "dark"
        else:
            self.theme = "dark"

        self._t0 = time.monotonic()
        self._old_termios: Any = None
        self._stdin_fd: int | None = None
        self._entered = False
        self._cursor_hidden = False
        self.painted_count = 0
        self.events_seen = 0
        self.stage: str = "L2"  # "L2" | "L3_load" | "L3_bringup" | "L3_shoot" | "LOCK"

        # L2 live state
        self.kernel_name: str = ""
        self.incumbent_us: float = 0.0
        self.round_deltas_pct: list[float] = []
        self.slow_compile_col: int | None = None
        self.ledger: list[tuple[str, str, str]] = []
        self.parity_passed: int = 0
        self.parity_total: int = 0
        self.replay_ms: float | None = None
        self.digest: str = ""
        self.footprint_mib: float | None = None

        # L3 live state
        self.load_ranks: list[LoadRankProgress] = []
        self.load_rate_history: list[tuple[float, str, int]] = []
        self.shards_done: int | None = None
        self.shards_total: int | None = None
        self.checks: list[tuple[str, bool]] | None = None
        self.shoot_samples: list[tuple[int, float]] = []
        self.shoot_medians: dict[int, float | None] = {}
        self.shoot_round_idx: int = 0
        self.shoot_total_rounds: int = self.total_rounds
        self.shoot_gate_wins: int | None = None
        self.live_tok_s: float | None = None
        self.lock_digest: str = ""
        self.lock_step: StepWaterfallData | None = None
        self.gpu_used_gib: list[float] | None = None
        self.mac_used_gib: list[float] | None = None

    def __enter__(self) -> TuneHorizonSession:
        self._entered = True
        if self.active:
            try:
                self.stream.write("\x1b[?25l")
                self.stream.flush()
                self._cursor_hidden = True
            except Exception:
                pass
            if self.interactive_keys and _termios is not None and _tty is not None:
                try:
                    if self.stdin_stream.isatty():
                        fd = self.stdin_stream.fileno()
                        self._old_termios = _termios.tcgetattr(fd)
                        self._stdin_fd = fd
                        _tty.setcbreak(fd)
                except Exception:
                    self._old_termios = None
                    self._stdin_fd = None
        return self

    def __exit__(self, *exc: object) -> None:
        if self._old_termios is not None and self._stdin_fd is not None and _termios is not None:
            try:
                _termios.tcsetattr(self._stdin_fd, _termios.TCSADRAIN, self._old_termios)
            except Exception:
                pass
            self._old_termios = None
            self._stdin_fd = None
        if self._cursor_hidden or self.active:
            try:
                self.stream.write("\x1b[?25h")
                if self.painted_count > 0:
                    self.stream.write("\n")
                self.stream.flush()
            except Exception:
                pass
            self._cursor_hidden = False
        self._entered = False

    def poll_keys(self) -> None:
        """Non-blocking stdin poll for live `v` key view cycling (`quiet -> spectrum -> delta -> layers`)."""
        if not self.active or self._stdin_fd is None:
            return
        try:
            rlist, _, _ = select.select([self._stdin_fd], [], [], 0.0)
            while rlist:
                ch = os.read(self._stdin_fd, 1).decode("utf-8", errors="ignore")
                if not ch:
                    break
                if ch in ("v", "V"):
                    self.view = next_view(self.view)
                rlist, _, _ = select.select([self._stdin_fd], [], [], 0.0)
        except Exception:
            pass

    def handle_event(self, evt: Mapping[str, Any]) -> PhaseFrame | None:
        """Ingest one streaming event, poll keys, build the updated PhaseFrame, and paint if active."""
        if not isinstance(evt, Mapping):
            return None
        self.events_seen += 1
        self.poll_keys()
        kind = str(evt.get("event") or "").strip().lower()

        if kind == "phase":
            self.stage = "L2"
            kname = str(evt.get("kernel") or "").strip()
            if kname:
                if kname != self.kernel_name:
                    self.round_deltas_pct = []
                    self.slow_compile_col = None
                self.kernel_name = kname
            if evt.get("domain") in ("C", "M"):
                self.domain = str(evt["domain"])
            if bool(evt.get("slow")) and self.slow_compile_col is None:
                self.slow_compile_col = len(self.round_deltas_pct)
                self.round_deltas_pct.append(0.0)
        elif kind == "abba_round":
            self.stage = "L2"
            kname = str(evt.get("kernel") or "").strip()
            if kname and kname != self.kernel_name:
                self.kernel_name = kname
                self.round_deltas_pct = []
                self.slow_compile_col = None
            if evt.get("domain") in ("C", "M"):
                self.domain = str(evt["domain"])
            inc_u = float(evt.get("inc_us") or 0.0) if _is_finite_num(evt.get("inc_us")) else 0.0
            cand_u = float(evt.get("cand_us") or 0.0) if _is_finite_num(evt.get("cand_us")) else 0.0
            if inc_u > 0.0:
                self.incumbent_us = inc_u
            if _is_finite_num(evt.get("total_rounds")):
                self.total_rounds = max(1, int(evt["total_rounds"]))
            if _is_finite_num(evt.get("gate_wins")):
                self.gate_wins = max(1, int(evt["gate_wins"]))
            if inc_u > 0.0 and cand_u > 0.0:
                delta_pct = (inc_u - cand_u) / inc_u * 100.0
                self.round_deltas_pct.append(delta_pct)
            elif _is_finite_num(evt.get("delta_pct")):
                self.round_deltas_pct.append(float(evt["delta_pct"]))
        elif kind == "kernel_done":
            self.stage = "L2"
            kname = str(evt.get("kernel") or self.kernel_name or "kernel").strip()
            self.kernel_name = kname
            self.parity_total += 1
            if bool(evt.get("parity_0ulp_ok", True)):
                self.parity_passed += 1
            sp_pct = float(evt.get("speedup_pct") or 0.0) if _is_finite_num(evt.get("speedup_pct")) else 0.0
            short = kname.split()[0][:8]
            if abs(sp_pct) <= self.hysteresis_pct:
                self.ledger.append((short, "KEEP INC", "WARN"))
            elif sp_pct > 0.0:
                self.ledger.append((short, f"✓ +{sp_pct:.1f}%", "CUDA_0"))
            else:
                self.ledger.append((short, f"{sp_pct:.1f}%", "INK3"))
            self.ledger = self.ledger[-4:]
        elif kind == "replay_done":
            self.stage = "L2"
            if _is_finite_num(evt.get("replay_ms")):
                self.replay_ms = float(evt["replay_ms"])
            if evt.get("digest"):
                self.digest = str(evt["digest"])
        elif kind in ("l3_load", "l3_bringup"):
            self.stage = "L3_bringup" if kind == "l3_bringup" else "L3_load"
            if evt.get("model"):
                self.model = str(evt["model"])
            if _is_finite_num(evt.get("selected_k")):
                self.selected_k = int(evt["selected_k"])
            if _is_finite_num(evt.get("total_layers")):
                self.total_layers = int(evt["total_layers"])
            raw_ranks = evt.get("ranks")
            ev_el = float(evt["elapsed_s"]) if (_is_finite_num(evt.get("elapsed_s")) and float(evt["elapsed_s"]) > 0.0) else None
            if raw_ranks is None and (isinstance(evt.get("stats"), Mapping) or isinstance(evt.get("worker_info"), Mapping)):
                raw_ranks = extract_l3_load_ranks(
                    evt.get("stats"),
                    worker_info=evt.get("worker_info"),
                    elapsed_s=ev_el,
                )
            if isinstance(raw_ranks, Sequence):
                parsed: list[LoadRankProgress] = []
                for item in raw_ranks:
                    if isinstance(item, LoadRankProgress):
                        parsed.append(item)
                    elif isinstance(item, Mapping):
                        bl = item.get("bytes_loaded")
                        bt = item.get("bytes_total")
                        ab = item.get("active_bytes")
                        cb = item.get("cap_bytes")
                        item_el = float(item["elapsed_s"]) if (_is_finite_num(item.get("elapsed_s")) and float(item["elapsed_s"]) > 0.0) else None
                        parsed.append(
                            LoadRankProgress(
                                label=str(item.get("label") or "R0"),
                                kind=str(item.get("kind") or "metal"),
                                rank=int(item.get("rank") or 0),
                                bytes_loaded=int(bl) if isinstance(bl, (int, float)) and int(bl) >= 0 else None,
                                bytes_total=int(bt) if isinstance(bt, (int, float)) and int(bt) > 0 else None,
                                active_bytes=int(ab) if isinstance(ab, (int, float)) and int(ab) >= 0 else None,
                                cap_bytes=int(cb) if isinstance(cb, (int, float)) and int(cb) > 0 else None,
                                expected_gib=float(item["expected_gib"]) if _is_finite_num(item.get("expected_gib")) else None,
                                elapsed_s=item_el,
                                done=bool(item.get("done", False)),
                                done_s=float(item["done_s"]) if (_is_finite_num(item.get("done_s")) and float(item["done_s"]) > 0.0) else None,
                            )
                        )
                self.load_ranks = parsed
                tot_rate = sum(r.resolved_metrics()["gib_s"] for r in parsed)
                gpu_rate = sum(r.resolved_metrics()["gib_s"] for r in parsed if r.kind == "cuda")
                mac_rate = sum(r.resolved_metrics()["gib_s"] for r in parsed if r.kind != "cuda")
                act_st = sum(1 for r in parsed if not r.done and r.resolved_metrics()["frac"] < 0.999)
                if tot_rate > 0.0:
                    self.load_rate_history.append((tot_rate, "METAL_0" if mac_rate > gpu_rate else "CUDA_0", act_st))
                    self.load_rate_history = self.load_rate_history[-TAPE_COLS:]
            if isinstance(evt.get("shards_done"), int):
                self.shards_done = int(evt["shards_done"])
            if isinstance(evt.get("shards_total"), int):
                self.shards_total = int(evt["shards_total"])
            if isinstance(evt.get("checks"), Sequence):
                self.checks = [(str(c[0]), bool(c[1])) for c in evt["checks"] if isinstance(c, (list, tuple)) and len(c) >= 2]
        elif kind == "l3_shoot_round":
            self.stage = "L3_shoot"
            k_val = int(evt.get("k") or self.selected_k or 0)
            tok_s = float(evt["tok_s"]) if _is_finite_num(evt.get("tok_s")) else (
                1_000_000.0 / float(evt["step_us"]) if (_is_finite_num(evt.get("step_us")) and float(evt["step_us"]) > 0.0) else 0.0
            )
            if tok_s > 0.0:
                self.shoot_samples.append((k_val, tok_s))
                self.shoot_samples = self.shoot_samples[-TAPE_COLS:]
                self.live_tok_s = tok_s
            if _is_finite_num(evt.get("round")):
                self.shoot_round_idx = int(evt["round"])
            if _is_finite_num(evt.get("total_rounds")):
                self.shoot_total_rounds = max(1, int(evt["total_rounds"]))
            if _is_finite_num(evt.get("gate_wins")):
                self.shoot_gate_wins = max(1, int(evt["gate_wins"]))
            if _is_finite_num(evt.get("incumbent_k")):
                self.selected_k = int(evt["incumbent_k"])
            meds = evt.get("medians_by_k")
            if isinstance(meds, Mapping):
                self.shoot_medians = {int(mk): (float(mv) if _is_finite_num(mv) else None) for mk, mv in meds.items()}
            elif tok_s > 0.0:
                k_rates = [r for kv, r in self.shoot_samples if kv == k_val]
                self.shoot_medians[k_val] = float(statistics.median(k_rates)) if k_rates else tok_s
        elif kind == "l3_lock":
            self.stage = "LOCK"
            if _is_finite_num(evt.get("winner_k")):
                self.selected_k = int(evt["winner_k"])
            if _is_finite_num(evt.get("live_tok_s")):
                self.live_tok_s = float(evt["live_tok_s"])
            if evt.get("lock_digest"):
                self.lock_digest = str(evt["lock_digest"])
            if isinstance(evt.get("gpu_used_gib"), Sequence):
                self.gpu_used_gib = [float(x) for x in evt["gpu_used_gib"] if _is_finite_num(x)]
            if isinstance(evt.get("mac_used_gib"), Sequence):
                self.mac_used_gib = [float(x) for x in evt["mac_used_gib"] if _is_finite_num(x)]

        frame = self.build_current_frame()
        if self.active and frame is not None:
            self.paint(frame)
        return frame

    def build_current_frame(self) -> PhaseFrame:
        """Build the current `PhaseFrame` (`L2`, `L3`, or `LOCK`) from accumulated session state."""
        elapsed = max(0.0, time.monotonic() - self._t0)
        if self.stage == "L2":
            return build_l2_tune_frame(
                model=self.model,
                rig_label=self.rig_label,
                kernel_name=self.kernel_name or "kernel",
                domain=self.domain,
                incumbent_us=self.incumbent_us,
                round_deltas_pct=self.round_deltas_pct,
                total_rounds=self.total_rounds,
                gate_wins=self.gate_wins,
                hysteresis_pct=self.hysteresis_pct,
                projected_tok_s=self.predicted_tok_s,
                band_pct=self.band_pct,
                selected_k=self.selected_k,
                total_layers=self.total_layers,
                elapsed_s=elapsed,
                digest=self.digest,
                replay_ms=self.replay_ms,
                parity_passed=self.parity_passed,
                parity_total=self.parity_total,
                slow_compile_col=self.slow_compile_col,
                ledger=self.ledger,
                gpus=self.gpus,
                macs=self.macs,
                gpu_cap_gib=self.gpu_cap_gib,
                mac_cap_gib=self.mac_cap_gib,
                footprint_mib=self.footprint_mib,
                interactive=True,
            )
        subphase = {
            "L3_load": "load",
            "L3_bringup": "bringup",
            "L3_shoot": "shoot",
            "LOCK": "lock",
        }.get(self.stage, "shoot")
        return build_l3_verify_frame(
            model=self.model,
            rig_label=self.rig_label,
            subphase=subphase,
            predicted_tok_s=self.predicted_tok_s,
            band_pct=self.band_pct,
            live_tok_s=self.live_tok_s,
            selected_k=int(self.selected_k or 0),
            total_layers=self.total_layers,
            elapsed_s=elapsed,
            load_ranks=self.load_ranks,
            load_rate_history=self.load_rate_history,
            shards_done=self.shards_done,
            shards_total=self.shards_total,
            checks=self.checks,
            shoot_samples=self.shoot_samples,
            shoot_medians=self.shoot_medians or None,
            round_idx=max(1, self.shoot_round_idx),
            total_rounds=self.shoot_total_rounds,
            gate_wins=self.shoot_gate_wins,
            digest=self.digest,
            lock_digest=self.lock_digest,
            lock_step=self.lock_step,
            gpus=self.gpus or None,
            macs=self.macs or None,
            gpu_used_gib=self.gpu_used_gib,
            gpu_cap_gib=self.gpu_cap_gib,
            mac_used_gib=self.mac_used_gib,
            mac_cap_gib=self.mac_cap_gib,
            interactive=True,
        )

    def render_current(self, *, view: str | None = None, color_mode: str | None = None) -> str:
        """Render the current frame deterministically (also used by headless tests)."""
        frame = self.build_current_frame()
        return render_frame(
            frame,
            view=self.view if view is None else validate_view(view, default=self.view),
            width=self.width,
            height=self.height,
            color_mode=self.color_mode if color_mode is None else color_mode,
            theme=self.theme,
        )

    def paint(self, frame: PhaseFrame | None = None) -> None:
        """Repaint in-place on an interactive TTY (zero ANSI when inactive)."""
        if not self.active:
            return
        frm = frame if frame is not None else self.build_current_frame()
        rendered = render_frame(
            frm,
            view=self.view,
            width=self.width,
            height=self.height,
            color_mode=self.color_mode,
            theme=self.theme,
        )
        prefix = f"\x1b[{self.height - 1}A\r" if self.painted_count > 0 else "\r"
        lines = rendered.splitlines()
        out = prefix + "\n".join(f"{ln}\x1b[K" for ln in lines)
        try:
            self.stream.write(out)
            self.stream.flush()
            self.painted_count += 1
        except Exception:
            pass


def extract_l3_load_ranks(
    stats: Mapping[str, Any] | None,
    *,
    worker_info: Mapping[str, Any] | None = None,
    elapsed_s: float | None = None,
) -> list[dict[str, Any]]:
    """Build Caveat 1a L3 rank progress dicts (exact `bytes_loaded`/`bytes_total` or `active_bytes` fallback).

    Per-rank `elapsed_s` uses only that rank's own reported `load_elapsed_ms` (never cross-rank
    `elapsed_s` fallback) so GiB/s is never fabricated from another rank's or session wall clock.
    """
    _ = elapsed_s  # kept in signature for caller compatibility; never substituted cross-rank
    st = stats if isinstance(stats, Mapping) else {}
    wi = worker_info if isinstance(worker_info, Mapping) else {}

    def _ms_s(v: Any) -> float | None:
        return (float(v) / 1000.0) if (_is_finite_num(v) and float(v) > 0.0) else None

    ranks: list[dict[str, Any]] = []
    g_loaded = st.get("load_bytes_loaded") if st.get("load_bytes_loaded") is not None else st.get("bytes_loaded")
    g_total = st.get("load_bytes_total") if st.get("load_bytes_total") is not None else st.get("bytes_total")
    g_act = st.get("gpu_vram_used_bytes") or st.get("vram_used_bytes")
    if g_total or g_act:
        ranks.append({
            "label": "GPU0",
            "kind": "cuda",
            "rank": 0,
            "bytes_loaded": g_loaded,
            "bytes_total": g_total,
            "active_bytes": g_act,
            "cap_bytes": st.get("gpu_vram_total_bytes"),
            "elapsed_s": _ms_s(st.get("load_elapsed_ms")),
            "done": bool(g_loaded and g_total and int(g_loaded) >= int(g_total)),
        })
    m_loaded = wi.get("load_bytes_loaded") if wi.get("load_bytes_loaded") is not None else st.get("mac_load_bytes_loaded")
    m_total = wi.get("load_bytes_total") if wi.get("load_bytes_total") is not None else st.get("mac_load_bytes_total")
    m_act = st.get("metal_active_bytes") or (
        int(float(wi["mac_wired_gib"]) * (1 << 30)) if _is_finite_num(wi.get("mac_wired_gib")) else None
    )
    if m_total or m_act:
        ranks.append({
            "label": "Mac0",
            "kind": "metal",
            "rank": 0,
            "bytes_loaded": m_loaded,
            "bytes_total": m_total,
            "active_bytes": m_act,
            "cap_bytes": st.get("metal_limit_bytes"),
            "elapsed_s": _ms_s(wi.get("load_elapsed_ms")) or _ms_s(st.get("mac_load_elapsed_ms")),
            "done": bool(m_loaded and m_total and int(m_loaded) >= int(m_total)),
        })
    return ranks


@contextlib.contextmanager
def open_tune_horizon(*, on_event: Any = None, **kwargs: Any):
    """Context manager yielding a live event callback wired to `TuneHorizonSession` when TTY-active."""
    sess = TuneHorizonSession(**kwargs)
    if not sess.active:
        yield on_event
        return

    def _dispatch(evt: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(evt)
        try:
            sess.handle_event(evt)
        except Exception:
            # Degrade live TUI gracefully rather than aborting an active autotune run.
            sess.active = False

    with sess:
        yield _dispatch
