# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for HybridAFD's Hardware-Semantic Color Contract.

Pure Python 3.9+ stdlib. Consumed by:
  - `cli/monitor_cmd.py` (live ANSI TUI + pure-SVG `docs/assets/monitor-hero.svg`)
  - `dashboard/card_svg.py` (README benchmark summary cards & fabric graphs)

Every semantic token carries:
  - `hex`: canonical `#RRGGBB` sRGB value
  - `ansi256`: SSH-safe xterm 256-color index (`0..255`)
  - `ansi16`: standard 16-color SGR name
  - `svg`: exact CSS/SVG color string (identical to `hex` except translucent line/grid rules)

Terminal background is never painted. Every color in the TUI is paired with a
texture or text label so `NO_COLOR` / `TERM=dumb` / non-TTY mode loses nothing.
"""
from __future__ import annotations

import os
import re
import select
import sys
import time
from dataclasses import dataclass
from typing import TextIO
from collections.abc import Mapping

try:
    import termios
except ImportError:  # Windows non-POSIX fallback
    termios = None  # type: ignore[assignment]

ANSI_RESET = "\x1b[0m"

ANSI16_SGR: dict[str, str] = {
    "black": "30",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "white": "37",
    "dim": "2",
    "bright_black": "90",
    "bright_red": "91",
    "bright_green": "92",
    "bright_yellow": "93",
    "bright_blue": "94",
    "bright_magenta": "95",
    "bright_cyan": "96",
    "bright_white": "97",
}


@dataclass(frozen=True)
class ColorToken:
    name: str
    hex: str
    ansi256: int
    ansi16: str
    svg: str | None = None

    @property
    def css(self) -> str:
        return self.svg if self.svg is not None else self.hex

    @property
    def rgb(self) -> tuple[int, int, int]:
        h = self.hex.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


TOKENS: dict[str, ColorToken] = {
    # Surfaces & inks
    "PLANE": ColorToken("PLANE", "#08090B", 232, "black"),
    "PANEL": ColorToken("PANEL", "#121316", 233, "black"),
    "SCREEN": ColorToken("SCREEN", "#07080A", 232, "black"),
    "RAISED": ColorToken("RAISED", "#191B1F", 234, "bright_black"),
    "LINE": ColorToken("LINE", "#1F2022", 235, "bright_black", svg="rgba(255,255,255,0.095)"),
    "LINE2": ColorToken("LINE2", "#393A3C", 237, "bright_black", svg="rgba(255,255,255,0.20)"),
    "GRID": ColorToken("GRID", "#17181A", 234, "bright_black", svg="rgba(255,255,255,0.06)"),
    "INK1": ColorToken("INK1", "#E8ECEF", 255, "bright_white"),
    "INK2": ColorToken("INK2", "#A7AFB9", 249, "white"),
    "INK3": ColorToken("INK3", "#7D8590", 245, "dim"),
    "INK4": ColorToken("INK4", "#4A515A", 239, "bright_black"),
    # Decode / tok/s magenta ramp
    "MAG_1": ColorToken("MAG_1", "#883467", 96, "magenta"),
    "MAG_2": ColorToken("MAG_2", "#B83B88", 132, "magenta"),
    "MAG_3": ColorToken("MAG_3", "#DB43A3", 169, "bright_magenta"),
    "MAG_4": ColorToken("MAG_4", "#FF6FB9", 205, "bright_magenta"),
    "MAG_5": ColorToken("MAG_5", "#F69DCD", 218, "bright_magenta"),
    # Prefill / TB5 RDMA / RoCEv2 cyan
    "CYAN": ColorToken("CYAN", "#5FD7E6", 80, "cyan"),
    "CYAN_FILL": ColorToken("CYAN_FILL", "#31B6C8", 38, "cyan"),
    # CUDA Blackwell lime
    "GREEN": ColorToken("GREEN", "#76A713", 106, "green"),
    "GREEN_T": ColorToken("GREEN_T", "#B4F04E", 149, "bright_green"),
    # Metal 4 worker 0 violet
    "VIOLET": ColorToken("VIOLET", "#7D77F2", 99, "blue"),
    "VIOLET_T": ColorToken("VIOLET_T", "#AAA5FF", 141, "bright_blue"),
    # Metal 4 worker 1 lavender
    "VIOLET_2": ColorToken("VIOLET_2", "#C4B5FD", 183, "bright_blue"),
    "VIOLET_2_T": ColorToken("VIOLET_2_T", "#DDD6FE", 189, "bright_blue"),
    # 10GbE TCP wire amber
    "WIRE_T": ColorToken("WIRE_T", "#E58F4A", 215, "yellow"),
    # Warn / fault
    "WARN": ColorToken("WARN", "#F2C230", 220, "bright_yellow"),
    "FAULT": ColorToken("FAULT", "#FF5D5A", 203, "bright_red"),
}

# Canonical CSS/SVG constants (100% compatible with dashboard/card_svg.py)
C_PLANE = TOKENS["PLANE"].css
C_PANEL = TOKENS["PANEL"].css
C_SCREEN = TOKENS["SCREEN"].css
C_RAISED = TOKENS["RAISED"].css
C_LINE = TOKENS["LINE"].css
C_LINE2 = TOKENS["LINE2"].css
C_GRID = TOKENS["GRID"].css
C_INK1 = TOKENS["INK1"].css
C_INK2 = TOKENS["INK2"].css
C_INK3 = TOKENS["INK3"].css
C_INK4 = TOKENS["INK4"].css
C_MAG_1 = TOKENS["MAG_1"].css
C_MAG_2 = TOKENS["MAG_2"].css
C_MAG_3 = TOKENS["MAG_3"].css
C_MAG_4 = TOKENS["MAG_4"].css
C_MAG_5 = TOKENS["MAG_5"].css
C_CYAN = TOKENS["CYAN"].css
C_CYAN_FILL = TOKENS["CYAN_FILL"].css
C_GREEN = TOKENS["GREEN"].css
C_GREEN_T = TOKENS["GREEN_T"].css
C_VIOLET = TOKENS["VIOLET"].css
C_VIOLET_T = TOKENS["VIOLET_T"].css
C_VIOLET_2 = TOKENS["VIOLET_2"].css
C_VIOLET_2_T = TOKENS["VIOLET_2_T"].css
C_WIRE_T = TOKENS["WIRE_T"].css
C_WARN = TOKENS["WARN"].css
C_FAULT = TOKENS["FAULT"].css


# TUI theme overrides: keep canonical `TOKENS` / `C_*` stable for lab SVG cards while
# boosting dark-terminal grey legibility (zero double-dimmed text), adding a
# WCAG-AA light-terminal palette (`--theme light` / live OSC 11), and an `adaptive`
# palette using default terminal foreground (`SGR 39`) whenever background luminance
# is unconfirmed (tmux/screen/slow SSH/--once) so primary numbers never go invisible.
TUI_DARK_TOKENS: dict[str, ColorToken] = {
    **TOKENS,
    "INK1": ColorToken("INK1", "#F0F4F8", 255, "bright_white"),
    "INK2": ColorToken("INK2", "#C2CBD6", 251, "white"),
    "INK3": ColorToken("INK3", "#939EAC", 247, "white"),
    "INK4": ColorToken("INK4", "#768394", 244, "bright_black"),
    "RULE": ColorToken("RULE", "#46505E", 239, "bright_black"),
    "TRACK": ColorToken("TRACK", "#4A5566", 239, "bright_black"),
    "MAG_2": ColorToken("MAG_2", "#A6377A", 132, "magenta"),
    "MAG_5": ColorToken("MAG_5", "#FF92CA", 218, "bright_magenta"),
    "CYAN_FILL": ColorToken("CYAN_FILL", "#35B8CA", 38, "cyan"),
    "GREEN": ColorToken("GREEN", "#84B81C", 106, "green"),
    "VIOLET": ColorToken("VIOLET", "#8B85F5", 99, "blue"),
    "VIOLET_T": ColorToken("VIOLET_T", "#B0ABFF", 141, "bright_blue"),
    "WIRE_T": ColorToken("WIRE_T", "#EC9A56", 215, "yellow"),
    "FAULT": ColorToken("FAULT", "#FF6461", 203, "bright_red"),
    # Horizon rank plies: rank 0 bright, rank 1 deep (>= 2:1 apart, both >= 3:1 on the plane);
    # *_1_INK is the rank-1 label ink (>= 4.5:1) so small text never inherits the deep fill.
    "CUDA_0": ColorToken("CUDA_0", "#B4F04E", 149, "bright_green"),
    "CUDA_1": ColorToken("CUDA_1", "#6F9F12", 64, "green"),
    "CUDA_1_INK": ColorToken("CUDA_1_INK", "#8FC424", 112, "green"),
    "METAL_0": ColorToken("METAL_0", "#B0ABFF", 147, "bright_magenta"),
    "METAL_1": ColorToken("METAL_1", "#6F68E6", 62, "magenta"),
    "METAL_1_INK": ColorToken("METAL_1_INK", "#9C96F8", 105, "magenta"),
}

TUI_LIGHT_TOKENS: dict[str, ColorToken] = {
    **TOKENS,
    "INK1": ColorToken("INK1", "#11161D", 233, "black"),
    "INK2": ColorToken("INK2", "#3B4451", 238, "black"),
    "INK3": ColorToken("INK3", "#5B6675", 241, "bright_black"),
    "INK4": ColorToken("INK4", "#8B95A3", 246, "bright_black"),
    "RULE": ColorToken("RULE", "#C7D0DA", 251, "white"),
    "TRACK": ColorToken("TRACK", "#DCE2E9", 253, "white"),
    "MAG_1": ColorToken("MAG_1", "#7B1651", 89, "magenta"),
    "MAG_2": ColorToken("MAG_2", "#851857", 89, "magenta"),
    "MAG_3": ColorToken("MAG_3", "#B51D73", 126, "magenta"),
    "MAG_4": ColorToken("MAG_4", "#D42685", 162, "magenta"),
    "MAG_5": ColorToken("MAG_5", "#E03A94", 168, "bright_magenta"),
    "CYAN": ColorToken("CYAN", "#007A94", 30, "cyan"),
    "CYAN_FILL": ColorToken("CYAN_FILL", "#006B82", 24, "cyan"),
    "GREEN": ColorToken("GREEN", "#4B7A0B", 64, "green"),
    "GREEN_T": ColorToken("GREEN_T", "#2E7D12", 28, "green"),
    "VIOLET": ColorToken("VIOLET", "#5E52DB", 62, "blue"),
    "VIOLET_T": ColorToken("VIOLET_T", "#4F46E5", 62, "blue"),
    "VIOLET_2": ColorToken("VIOLET_2", "#6D28D9", 56, "blue"),
    "VIOLET_2_T": ColorToken("VIOLET_2_T", "#7C3AED", 92, "magenta"),
    "WIRE_T": ColorToken("WIRE_T", "#B85609", 130, "yellow"),
    "WARN": ColorToken("WARN", "#8F5E00", 94, "yellow"),
    "FAULT": ColorToken("FAULT", "#C82323", 160, "red"),
    # Horizon rank plies on a light plane: rank 0 deep, rank 1 lighter (same >= 2:1 / >= 3:1 / >= 4.5:1 targets).
    "CUDA_0": ColorToken("CUDA_0", "#1F6B0A", 22, "green"),
    "CUDA_1": ColorToken("CUDA_1", "#66A012", 64, "bright_green"),
    "CUDA_1_INK": ColorToken("CUDA_1_INK", "#3F7A0C", 28, "green"),
    "METAL_0": ColorToken("METAL_0", "#3F35C8", 56, "blue"),
    "METAL_1": ColorToken("METAL_1", "#8E7FF2", 99, "bright_blue"),
    "METAL_1_INK": ColorToken("METAL_1_INK", "#5B4FE0", 62, "blue"),
}

# Unconfirmed-background safe palette: INK1/INK2 emit terminal default foreground (`SGR 39`,
# handled in `fg_escape`) and neutral mid-greys/accents remain >= 3:1 on both dark and light planes
# across truecolor, xterm-256, 16-color, and GNU screen.
TUI_ADAPTIVE_TOKENS: dict[str, ColorToken] = {
    **TUI_DARK_TOKENS,
    "INK1": ColorToken("INK1", "#7B8794", 243, "bright_black"),
    "INK2": ColorToken("INK2", "#7B8794", 243, "bright_black"),
    "INK3": ColorToken("INK3", "#76828F", 243, "bright_black"),
    "INK4": ColorToken("INK4", "#6E7B8C", 243, "bright_black"),
    "RULE": ColorToken("RULE", "#6E7B8C", 243, "bright_black"),
    "TRACK": ColorToken("TRACK", "#6E7B8C", 243, "bright_black"),
    "CYAN": ColorToken("CYAN", "#0098B5", 31, "cyan"),
    "CYAN_FILL": ColorToken("CYAN_FILL", "#0088A3", 30, "cyan"),
    "CUDA_0": ColorToken("CUDA_0", "#469E12", 64, "green"),
    "CUDA_1": ColorToken("CUDA_1", "#2B7A0B", 28, "green"),
    "CUDA_1_INK": ColorToken("CUDA_1_INK", "#3D8E14", 28, "green"),
    "METAL_0": ColorToken("METAL_0", "#8B7CF6", 99, "bright_blue"),
    "METAL_1": ColorToken("METAL_1", "#5448D4", 62, "blue"),
    "METAL_1_INK": ColorToken("METAL_1_INK", "#6B60E6", 62, "blue"),
    "WARN": ColorToken("WARN", "#C87A00", 136, "yellow"),
    "FAULT": ColorToken("FAULT", "#E03E3E", 160, "red"),
}

TUI_THEMES: dict[str, dict[str, ColorToken]] = {
    "dark": TUI_DARK_TOKENS,
    "light": TUI_LIGHT_TOKENS,
}

# Nominal terminal planes the TUI contrast targets are verified against (terminal background is never painted).
TUI_NOMINAL_BG: dict[str, str] = {
    "dark": "#08090B",
    "light": "#FAFBFC",
}


def relative_luminance(hex_color: str) -> float:
    """WCAG 2.x relative luminance of an `#RRGGBB` sRGB color."""
    h = hex_color.lstrip("#")
    chans = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        chans.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]


def contrast_ratio(hex_a: str, hex_b: str) -> float:
    """WCAG 2.x contrast ratio (1.0..21.0) between two `#RRGGBB` colors."""
    hi, lo = sorted((relative_luminance(hex_a), relative_luminance(hex_b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)

_OSC11_RGB_RE = re.compile(r"rgb:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})")
_DA1_REPLY_RE = re.compile(rb"\x1b\[\?[\d;]*c")


def _probe_osc11_light(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    timeout_s: float = 0.18,
) -> bool | None:
    """Best-effort interactive TTY OSC 11 background luminance query (returns True if light, False if dark, None if unknown).

    Appends a DA1 sentinel (`\\x1b[c`) so terminals that ignore OSC 11 return immediately
    and late OSC 11 replies never leak into subsequent shell input.
    """
    if termios is None:
        return None
    in_s = sys.stdin if stdin is None else stdin
    out_s = sys.stdout if stdout is None else stdout
    try:
        if not (in_s.isatty() and out_s.isatty()):
            return None
        fd = in_s.fileno()
        # Avoid SIGTTOU stop if launched in a background process group.
        try:
            if hasattr(os, "tcgetpgrp") and os.tcgetpgrp(fd) != os.getpgrp():
                return None
        except OSError:
            pass
        orig = termios.tcgetattr(fd)
    except Exception:
        return None
    try:
        new = list(orig)
        new[3] = new[3] & ~(termios.ICANON | termios.ECHO)
        termios.tcsetattr(fd, termios.TCSANOW, new)
        out_s.write("\x1b]11;?\x07\x1b[c")
        out_s.flush()
        buf = bytearray()
        end_mono = time.monotonic() + max(0.005, float(timeout_s))
        saw_osc = False
        while len(buf) < 128:
            rem = end_mono - time.monotonic()
            if rem <= 0:
                break
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                break
            chunk = os.read(fd, 128 - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
            if b"\x07" in buf or b"\x1b\\" in buf:
                saw_osc = True
            if _DA1_REPLY_RE.search(buf):
                break
            if saw_osc and b"\x1b[?" not in buf:
                # Give DA1 a brief 80ms tail to drain cleanly if OSC 11 arrived first
                end_mono = min(end_mono, time.monotonic() + 0.08)
    except Exception:
        return None
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSANOW, orig)
        except Exception:
            pass
    m = _OSC11_RGB_RE.search(buf.decode("ascii", errors="ignore"))
    if not m:
        return None

    def _norm(h: str) -> float:
        return int(h, 16) / float((1 << (4 * len(h))) - 1)

    r, g, b = _norm(m.group(1)), _norm(m.group(2)), _norm(m.group(3))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return luminance >= 0.55


def detect_theme_with_confidence(
    stream: TextIO | None = None,
    env: Mapping[str, str] | None = None,
    requested: str = "auto",
    *,
    probe_osc11: bool = True,
    stdin: TextIO | None = None,
) -> tuple[str, bool]:
    """Detect terminal background theme and whether it was positively confirmed.

    Returns `(theme, confirmed)` where `confirmed=True` only when the user passed
    `--theme dark|light|adaptive` explicitly or live OSC 11 returned actual background RGB.
    When `confirmed=False`, callers default to crisp `'dark'` (while `--theme adaptive`
    remains explicitly selectable for default foreground SGR 39).
    """
    req = (requested or "auto").strip().lower()
    if req in ("dark", "light", "adaptive"):
        return req, True
    if probe_osc11 and env is None:
        is_light = _probe_osc11_light(stdin=stdin, stdout=stream)
        if is_light is True:
            return "light", True
        if is_light is False:
            return "dark", True
    environ = os.environ if env is None else env
    colorfgbg = str(environ.get("COLORFGBG") or "").strip()
    if colorfgbg:
        parts = [p for p in colorfgbg.split(";") if p.strip().isdigit()]
        if parts:
            bg_idx = int(parts[-1])
            # Standard xterm/rxvt/iTerm2 COLORFGBG convention: 7 or 15 = light bg; 0..6 or 8 = dark bg
            return ("light" if bg_idx in (7, 15) else "dark"), False
    return "dark", False


def detect_theme(
    stream: TextIO | None = None,
    env: Mapping[str, str] | None = None,
    requested: str = "auto",
    *,
    probe_osc11: bool = True,
    stdin: TextIO | None = None,
) -> str:
    """Detect terminal background theme: 'dark' or 'light'."""
    theme, _confirmed = detect_theme_with_confidence(
        stream=stream,
        env=env,
        requested=requested,
        probe_osc11=probe_osc11,
        stdin=stdin,
    )
    return theme


def detect_ply_mode(
    env: Mapping[str, str] | None = None,
    requested: str = "auto",
) -> str:
    """Resolve rank ply mode: 'solid' (fused half-blocks) or 'rows' (separate bars).

    `auto` uses 'rows' on macOS Terminal.app (which adds vertical line gaps between
    fused half-blocks by default) and 'solid' on modern terminals.
    """
    req = (requested or "auto").strip().lower()
    if req in ("solid", "rows"):
        return req
    environ = os.environ if env is None else env
    term_program = str(environ.get("TERM_PROGRAM") or "").strip().lower()
    if term_program == "apple_terminal":
        return "rows"
    return "solid"


_TRUECOLOR_TERMS = frozenset({
    "xterm-ghostty",
    "xterm-kitty",
    "foot",
    "foot-extra",
    "alacritty",
    "wezterm",
})


def detect_color_mode(
    stream: TextIO | None = None,
    env: Mapping[str, str] | None = None,
    requested: str = "auto",
) -> str:
    """Detect terminal color capability: 'none', '16', '256', or 'truecolor'."""
    req = (requested or "auto").strip().lower()
    if req in ("none", "16", "256", "truecolor"):
        return req
    environ = os.environ if env is None else env
    if environ.get("NO_COLOR"):
        return "none"
    term = str(environ.get("TERM") or "").strip().lower()
    if term == "dumb":
        return "none"
    out_stream = sys.stdout if stream is None else stream
    try:
        is_tty = bool(out_stream.isatty())
    except Exception:
        is_tty = False
    if not is_tty:
        return "none"
    colorterm = str(environ.get("COLORTERM") or "").strip().lower()
    # GNU screen 4.x does not support 24-bit SGR even when COLORTERM, ITERM_SESSION_ID, or TMUX is inherited.
    in_gnu_screen = (term.startswith("screen") and not environ.get("TMUX")) or bool(environ.get("STY"))
    if in_gnu_screen and not term.endswith("-direct"):
        return "256" if ("256color" in term or term == "screen" or term.startswith("screen.")) else "16"
    if term in ("xterm-color", "xterm-16color", "xterm-mono"):
        return "16"
    if colorterm in ("truecolor", "24bit") or term in _TRUECOLOR_TERMS or term.endswith("-direct"):
        return "truecolor"
    term_program = str(environ.get("TERM_PROGRAM") or "").strip().lower()
    if (
        term_program in {"iterm.app", "wezterm", "ghostty", "warpterminal", "vscode", "hyper", "alacritty"}
        or bool(environ.get("ITERM_SESSION_ID"))
        or bool(environ.get("KITTY_WINDOW_ID"))
    ):
        return "truecolor"
    if "256color" in term or term.startswith("xterm-"):
        return "256"
    return "16"


def fg_escape(
    token_name: str,
    mode: str,
    *,
    bold: bool = False,
    dim: bool = False,
    reverse: bool = False,
    theme: str = "dark",
) -> str:
    """Return foreground-only ANSI SGR escape sequence for a semantic token (never paints bg)."""
    if mode == "none":
        return ""
    palette = TUI_ADAPTIVE_TOKENS if theme == "adaptive" else TUI_THEMES.get(theme, TUI_DARK_TOKENS)
    tok = palette[token_name] if token_name in palette else TOKENS[token_name]
    codes: list[str] = []
    if theme == "adaptive" and token_name in ("INK1", "INK2"):
        if bold or token_name == "INK1":
            codes.append("1")
        if dim:
            codes.append("2")
        if reverse:
            codes.append("7")
        codes.append("39")
        return f"\x1b[{';'.join(codes)}m"
    if bold:
        codes.append("1")
    if dim:
        codes.append("2")
    if reverse:
        codes.append("7")
    if mode == "truecolor":
        r, g, b = tok.rgb
        codes.append(f"38;2;{r};{g};{b}")
    elif mode == "256":
        codes.append(f"38;5;{tok.ansi256}")
    else:
        sgr = ANSI16_SGR[tok.ansi16]
        if not (sgr == "2" and dim):
            codes.append(sgr)
    return f"\x1b[{';'.join(codes)}m"


def style_text(
    text: str,
    token_name: str,
    mode: str,
    *,
    bold: bool = False,
    dim: bool = False,
    reverse: bool = False,
    theme: str = "dark",
) -> str:
    """Wrap text with foreground-only ANSI style for `token_name`, or return plain text in `none` mode."""
    if not text or mode == "none":
        return text
    return f"{fg_escape(token_name, mode, bold=bold, dim=dim, reverse=reverse, theme=theme)}{text}{ANSI_RESET}"
