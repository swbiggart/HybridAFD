# SPDX-License-Identifier: Apache-2.0
"""SSH-native real-time terminal monitor (`./hybridafd monitor`, "Horizon" layout).

Pure Python 3.9+ stdlib. Zero HTTP server, zero open listening ports, zero external deps.
Polls coordinator `/afd_stats` at 2 Hz by default (configurable 0.25–5.0 s, single-threaded
accept-loop safe), prefers `api_port/health` (`live.decode_tokens_per_second`) with Prometheus
`/metrics` delta fallback, and optionally polls dedicated Metal worker `AFD_OP_HELLO` +
`AFD_OP_HEALTH` (`<8I14Q`) sockets plus one-shot `AFD_OP_MODEL_INFO` (op 6) and
`AFD_OP_WORKER_INFO` (op 7) metadata.

Also supports `--replay <receipt.json>` for zero-hardware demos, deterministic tests,
and rendering the pure-SVG README hero (`--render-svg <out.svg>`) from the exact same
`MonitorFrame` model and `cli/palette.py` color contract.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable
from collections.abc import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from xml.sax.saxutils import escape as xml_escape

try:
    import termios
    import tty
except ImportError:  # Windows non-POSIX fallback
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

from cli.catalog import Catalog
from cli.errors import HybridAFDError
from cli.eval_monitor import EvalTail
from cli.monitor_gate5 import (
    DagOccupancyData, gate5_from_bundle, gate5_from_receipt, live_gate5,
    occupancy_from_stats as occupancy_from_stats,
)
from cli.palette import (
    C_LINE2,
    C_PLANE,
    C_SCREEN,
    TOKENS,
    TUI_DARK_TOKENS,
    detect_color_mode,
    detect_ply_mode,
    detect_theme as detect_theme,
    detect_theme_with_confidence,
    style_text,
)
from cli.ports import (
    DEFAULT_API_PORT,
    DEFAULT_STATS_PORT as DEFAULT_STATS_PORT,
    DEFAULT_WORKER_PORT,
    default_stats_port,
)
from cli.receipt_evidence import unpack as unpack_receipt
from cli.schemas import BENCHMARK_SCHEMA

try:
    from cli.horizon_tui import (
        ANSI_RE,
        GIB,
        HORIZON_HEIGHT,
        HORIZON_WIDTH,
        PLY_MODES,
        SPARK_BLOCKS,
        SVG_DRAWN_GLYPHS,
        TAPE_COLS,
        TAPE_VIEWS,
        VIEW_MODES,
        HorizonMonitorState,
        MonitorLockBaseline,
        StepWaterfallData,
        TapePollSample,
        _BIG_DIGITS,
        _Canvas,
        _GUTTER,
        _MAX_CONTENT_WIDTH,
        _Part,
        _alloc_bar_widths,
        _big_rows,
        _canvas_to_ansi,
        _plen,
        _svg_num,
        _vis_len,
        canvas_to_svg,
        derive_median_lock_baseline,
        layout_monitor_tape_canvas,
        load_monitor_lock_baseline,
        next_view,
        render_frame,
        render_too_small,
        validate_view,
    )
    _HORIZON_TUI_AVAILABLE = True
except ImportError:  # v0.1.0 export without cli/horizon_tui.py
    _HORIZON_TUI_AVAILABLE = False
    VIEW_MODES: tuple[str, ...] = ("layers", "spectrum", "quiet", "delta")  # type: ignore[no-redef]
    TAPE_VIEWS: tuple[str, ...] = ("quiet", "spectrum", "delta")  # type: ignore[no-redef]
    PLY_MODES: tuple[str, ...] = ("solid", "rows")  # type: ignore[no-redef]
    HORIZON_WIDTH = 96  # type: ignore[misc]
    HORIZON_HEIGHT = 22  # type: ignore[misc]
    _GUTTER = 10  # type: ignore[misc]
    _MAX_CONTENT_WIDTH = 104  # type: ignore[misc]
    TAPE_COLS = 60  # type: ignore[misc]
    SPARK_BLOCKS = "▁▂▃▄▅▆▇█"  # type: ignore[misc]
    ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")  # type: ignore[misc]
    GIB = float(1 << 30)  # type: ignore[misc]
    _Part = tuple  # type: ignore[misc]
    _BIG_DIGITS: dict[str, tuple[str, str, str]] = {  # type: ignore[no-redef]
        "0": ("█▀█", "█ █", "▀▀▀"), "1": ("▀█ ", " █ ", "▀▀▀"), "2": ("▀▀█", "▄▀▀", "▀▀▀"),
        "3": ("▀▀█", " ▀█", "▀▀▀"), "4": ("█ █", "▀▀█", "  ▀"), "5": ("█▀▀", "▀▀█", "▀▀▀"),
        "6": ("█▀▀", "█▀█", "▀▀▀"), "7": ("▀▀█", "  █", "  ▀"), "8": ("█▀█", "█▀█", "▀▀▀"),
        "9": ("█▀█", "▀▀█", "▀▀▀"), ".": (" ", " ", "▄"), "-": ("   ", "▀▀▀", "   "),
    }
    _FB_SVG_BOTTOM = {"▁": 1, "▂": 2, "▃": 3, "▄": 4, "▅": 5, "▆": 6, "▇": 7, "█": 8}
    _FB_SVG_TOP = {"▀": 4, "▔": 1}
    _FB_SVG_QUAD = {"▖": (0, 1), "▗": (1, 1), "▘": (0, 0), "▝": (1, 0), "▌": (0, 2), "▐": (1, 2)}
    _FB_SVG_RULES = "─┄├┤"
    SVG_DRAWN_GLYPHS = frozenset(_FB_SVG_BOTTOM) | frozenset(_FB_SVG_TOP) | frozenset(_FB_SVG_QUAD) | frozenset(_FB_SVG_RULES)  # type: ignore[misc]
    HorizonMonitorState = Any  # type: ignore[misc,assignment]
    MonitorLockBaseline = Any  # type: ignore[misc,assignment]
    StepWaterfallData = Any  # type: ignore[misc,assignment]
    derive_median_lock_baseline = None  # type: ignore[assignment]
    layout_monitor_tape_canvas = None  # type: ignore[assignment]
    load_monitor_lock_baseline = None  # type: ignore[assignment]
    render_too_small = None  # type: ignore[assignment]

    @dataclasses.dataclass
    class TapePollSample:  # type: ignore[no-redef]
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
        active_slots: int = 0
        waiting_slots: int = 0
        answered: bool = True
        worker_ok: bool = True

        @property
        def has_datum(self) -> bool:
            return self.answered and (self.tok_s is not None or self.prefill_busy_pct >= 2.0)

        def to_dict(self) -> dict[str, Any]:
            return dataclasses.asdict(self)

    def next_view(cur: str) -> str:  # type: ignore[no-redef]
        return "layers"

    def validate_view(raw: str | None, *, default: str = "layers") -> str:  # type: ignore[no-redef]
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

    def _vis_len(s: str) -> int:  # type: ignore[no-redef]
        return len(ANSI_RE.sub("", s))

    def _plen(parts: Sequence[_Part]) -> int:  # type: ignore[no-redef]
        return sum(len(p[0]) for p in parts)

    def _big_rows(text: str) -> list[str]:  # type: ignore[no-redef]
        rows = ["", "", ""]
        for i, ch in enumerate(text):
            g = _BIG_DIGITS.get(ch, _BIG_DIGITS["-"])
            for r in range(3):
                rows[r] += (" " if i else "") + g[r]
        return rows

    def _svg_num(v: float) -> str:  # type: ignore[no-redef]
        s = f"{v:.1f}"
        return s[:-2] if s.endswith(".0") else s

    def _alloc_bar_widths(parts: Sequence[float], total_w: int, scale_max: float) -> list[int]:  # type: ignore[no-redef]
        if total_w <= 0 or scale_max <= 0:
            return [0] * len(parts)
        raw = [max(0.0, v) / scale_max * total_w for v in parts]
        widths = [int(math.floor(x)) for x in raw]
        for i, v in enumerate(parts):
            if v > 0 and widths[i] == 0 and sum(widths) < total_w:
                widths[i] = 1
        target_sum = min(total_w, int(round(sum(raw))))
        for i in sorted(range(len(parts)), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True):
            if sum(widths) >= target_sum:
                break
            if parts[i] > 0:
                widths[i] += 1
        while sum(widths) > total_w:
            widths[max(range(len(widths)), key=lambda i: widths[i])] -= 1
        return widths

    class _Canvas:  # type: ignore[no-redef]
        def __init__(self, width: int) -> None:
            self.width = int(width)
            self.rows: list[list[Any]] = []
            self.tags: list[str] = []
            self.lane_tags: list[list[Any]] = []

        def row(self, tag: str = "") -> int:
            self.rows.append([None] * self.width)
            self.lane_tags.append([None] * self.width)
            self.tags.append(tag)
            return len(self.rows) - 1

        def register_lane(self, rows: Sequence[int], **_: Any) -> str:
            return f"r{rows[0]}"

        def put(self, r: int, c: int, text: str, tok: str = "INK2", *, bold: bool = False, dim: bool = False, reverse: bool = False, lane: str | None = None) -> int:
            cells = self.rows[r]
            for ch in text:
                if ch != " " and 0 <= c < self.width:
                    cells[c] = (ch, tok, bool(bold), bool(dim))
                c += 1
            return c

        def seq(self, r: int, c: int, parts: Sequence[_Part], *, lane: str | None = None) -> int:
            for p in parts:
                c = self.put(r, c, p[0], p[1] if len(p) > 1 else "INK2", bold=bool(p[2]) if len(p) > 2 else False, dim=bool(p[3]) if len(p) > 3 else False)
            return c

        def right(self, r: int, parts: Sequence[_Part], end: int | None = None) -> int:
            start = ((self.width - 1) if end is None else end) - _plen(parts)
            self.seq(r, start, parts)
            return start

        def free(self, r: int, c: int, n: int) -> bool:
            if n <= 0 or c < 0 or c + n > self.width - 1:
                return False
            return all(cell is None for cell in self.rows[r][max(0, c - 1) : min(self.width, c + n + 1)])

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

    def _canvas_to_ansi(cv: _Canvas, color_mode: str, theme: str) -> str:  # type: ignore[no-redef]
        lines: list[str] = []
        for cells in cv.rows:
            last = max((i for i, x in enumerate(cells) if x is not None), default=-1)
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
                    style = cell[1:]
                    end = c + 1
                    while e <= last:
                        nxt = cells[e]
                        if nxt is None:
                            e += 1
                        elif nxt[1:] == style:
                            e += 1
                            end = e
                        else:
                            break
                    e = end
                    text = "".join(x[0] if x is not None else " " for x in cells[c:e])
                    out.append(style_text(text, style[0], color_mode, bold=style[1], dim=style[2], theme=theme))
                c = e
            lines.append("".join(out))
        return "\n".join(lines)

    def canvas_to_svg(cv: _Canvas, *, caption: str = "", aria_label: str = "HybridAFD Horizon", width_px: int = 960, theme: str = "dark") -> str:  # type: ignore[no-redef]
        cols = cv.width
        cell_w, cell_h, font_px = 9.6, 20.0, 15.8
        pad_x, pad_y = max(12.0, (width_px - cols * cell_w) / 2.0), 20.0
        W = int(width_px)
        cap_y = pad_y + len(cv.rows) * cell_h + 12.0
        H = int(cap_y + 36.0)
        font_m = "ui-monospace,'SF Mono',SFMono-Regular,Menlo,Consolas,monospace"
        font_u = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
        esc = lambda s: xml_escape(str(s), {'"': "&quot;", "'": "&#39;"})  # noqa: E731
        ink2 = TUI_DARK_TOKENS["INK2"].hex
        def _hex(tok: str) -> str:
            return TUI_DARK_TOKENS[tok].hex if tok in TUI_DARK_TOKENS else TOKENS[tok].hex
        def _attrs(tok: str, bold: bool, dim: bool, text: bool) -> str:
            col = _hex(tok)
            a = "" if (text and col == ink2) else f' fill="{col}"'
            if text and bold:
                a += ' font-weight="700"'
            if dim:
                a += ' opacity=".42"'
            return a
        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(aria_label)}">',
            f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="11.5" fill="{C_PLANE}" stroke="{C_LINE2}"/>',
            f'<g font-family="{font_m}" font-size="{font_px}" fill="{ink2}">',
        ]
        for r, cells in enumerate(cv.rows):
            y0, c = pad_y + r * cell_h, 0
            while c < cols:
                cell = cells[c]
                if cell is None:
                    c += 1
                    continue
                ch, tok, bold, dim = cell
                style, x0, e = (tok, bold, dim), pad_x + c * cell_w, c
                if ch in _FB_SVG_BOTTOM or ch in _FB_SVG_TOP:
                    tbl, top = (_FB_SVG_BOTTOM, False) if ch in _FB_SVG_BOTTOM else (_FB_SVG_TOP, True)
                    while e < cols and cells[e] is not None and cells[e][0] in tbl and cells[e][1:] == style:
                        e += 1
                    edge = y0 if top else y0 + cell_h
                    d, i = [f"M{_svg_num(x0)} {_svg_num(edge)}"], c
                    while i < e:
                        j = i
                        while j < e and cells[j][0] == cells[i][0]:
                            j += 1
                        h = cell_h * tbl[cells[i][0]] / 8.0
                        d.append(f"V{_svg_num(edge + h if top else edge - h)}H{_svg_num(pad_x + j * cell_w)}")
                        i = j
                    d.append(f"V{_svg_num(edge)}Z")
                    out.append(f'<path d="{"".join(d)}"{_attrs(tok, bold, dim, False)}/>')
                elif ch in _FB_SVG_QUAD:
                    while e < cols and cells[e] == cell:
                        e += 1
                    dx, vp = _FB_SVG_QUAD[ch]
                    qy, qh = (y0, cell_h) if vp == 2 else ((y0 + cell_h / 2.0, cell_h / 2.0) if vp == 1 else (y0, cell_h / 2.0))
                    for i in range(c, e):
                        out.append(f'<rect x="{_svg_num(pad_x + i * cell_w + dx * cell_w / 2.0)}" y="{_svg_num(qy)}" width="{_svg_num(cell_w / 2.0)}" height="{_svg_num(qh)}"{_attrs(tok, bold, dim, False)}/>')
                elif ch in "─┄":
                    while e < cols and cells[e] == cell:
                        e += 1
                    dash = ' stroke-dasharray="3 3"' if ch == "┄" else ""
                    op = ' opacity=".42"' if dim else ""
                    out.append(f'<path d="M{_svg_num(x0)} {_svg_num(y0 + cell_h / 2.0)}H{_svg_num(pad_x + e * cell_w)}" fill="none" stroke="{_hex(tok)}" stroke-width="1.3"{dash}{op}/>')
                elif ch in "├┤":
                    e = c + 1
                    mx, my, arm = x0 + cell_w / 2.0, y0 + cell_h / 2.0, (x0 + cell_w if ch == "├" else x0)
                    op = ' opacity=".42"' if dim else ""
                    out.append(f'<path d="M{_svg_num(mx)} {_svg_num(y0 + 4)}V{_svg_num(y0 + cell_h - 4)}M{_svg_num(mx)} {_svg_num(my)}H{_svg_num(arm)}" fill="none" stroke="{_hex(tok)}" stroke-width="1.3"{op}/>')
                else:
                    while e < cols:
                        nxt = cells[e]
                        if nxt is None:
                            ahead = cells[e + 1] if e + 1 < cols else None
                            if ahead is not None and ahead[1:] == style and ahead[0] not in SVG_DRAWN_GLYPHS:
                                e += 1
                                continue
                            break
                        if nxt[1:] != style or nxt[0] in SVG_DRAWN_GLYPHS:
                            break
                        e += 1
                    txt = "".join(x[0] if x is not None else " " for x in cells[c:e])
                    tl = f' textLength="{_svg_num((e - c) * cell_w)}"' if e - c > 1 else ""
                    out.append(f'<text x="{_svg_num(x0)}" y="{_svg_num(y0 + 14.6)}"{tl}{_attrs(tok, bold, dim, True)}>{esc(txt)}</text>')
                c = e
        out.append("</g>")
        out.append(f'<rect x="20" y="{_svg_num(cap_y)}" width="{W - 40}" height="24" rx="4" fill="{C_SCREEN}"/>')
        out.append(f'<text x="{W // 2}" y="{_svg_num(cap_y + 16)}" text-anchor="middle" font-family="{font_u}" font-size="11.2" fill="{TUI_DARK_TOKENS["INK3"].hex}">{esc(caption)}</text>')
        out.append("</svg>\n")
        return "\n".join(out)

# Binary AFD wire protocol constants (matching proto/afd_protocol.h)
AFD_PROTO_VERSION = 1
AFD_WIRE_MAGIC = 0x41464431
AFD_OP_HEALTH = 1
AFD_OP_PING = 4
AFD_OP_MODEL_INFO = 6
AFD_OP_WORKER_INFO = 7
AFD_OP_HELLO = 8
AFD_OP_BENCH_PROBE = 9
AFD_OP_TUNING_DIGEST = 10
AFD_OP_ERR = 0xFFFF
AFD_STATUS_OK = 0
AFD_STATUS_UNAUTHORIZED = 1
AFD_STATUS_INVALID_REQ = 2
AFD_STATUS_INTERNAL_ERR = 3
AFD_STATUS_BUSY = 4
AFD_CAP_WORKER_INFO = 0x00000008
AFD_CAP_AUTH_REQUIRED = 0x00000010
AFD_CAP_DUAL_STRIPED = 0x00000020
AFD_CAP_BENCH_PROBE = 0x00000040
AFD_CAP_TUNING_DIGEST = 0x00000080
AFD_CAP_PROBE_ONLY = 0x00000100
AFD_MAX_CTRL_PAYLOAD = 65536
AFD_HDR_FMT = "<IHHII"
AFD_HDR_SZ = struct.calcsize(AFD_HDR_FMT)  # 16 bytes
HELLO_RESP_FMT = "<II"
HELLO_RESP_SZ = struct.calcsize(HELLO_RESP_FMT)  # 8 bytes
MODEL_INFO_FMT = "<8I"
MODEL_INFO_SZ = struct.calcsize(MODEL_INFO_FMT)  # 32 bytes
MAC_HEALTH_FMT = "<8I14Q"
MAC_HEALTH_SZ = struct.calcsize(MAC_HEALTH_FMT)  # 144 bytes
FP4_MODE_NAMES = {0: "mxfp4", 1: "nvfp4", 2: "fp8b128", 3: "bf16"}
WINDOW_CHOICES = (1, 3, 10)
DEFAULT_POLL_INTERVAL = 0.5
MIN_POLL_INTERVAL = 0.25
MAX_POLL_INTERVAL = 5.0
_LINK_2P5_RX = re.compile(r"2[._p]5\s*g")  # tcp_2_5gbe / tcp_2.5gbe / tcp_2p5gbe


# =============================================================================
# Frame Model (Single SoT for Live TUI, --once, --json, --replay, and SVG Hero)
# =============================================================================
@dataclasses.dataclass
class ResidencyRow:
    label: str
    kind: str  # "cuda" | "metal" | "metal_r1"
    used_gib: float | None = None
    cap_gib: float | None = None
    status: str = "ok"  # "ok" | "snapshot" | "unmonitored" | "breach"
    note: str = ""


@dataclasses.dataclass
class GuardItem:
    label: str
    text: str
    breach: bool = False
    dim: bool = False


@dataclasses.dataclass
class SourceStatus:
    name: str
    ok: bool | None  # True=✓, False=✗, None=unconfigured/replay
    detail: str = ""


@dataclasses.dataclass
class MonitorFrame:
    mode: str  # "live" | "replay"
    model: str
    local_layers: int | None = None
    total_layers: int | None = None
    tp_size: int = 1
    ep_world: int = 1
    drafter: str | None = None
    state: str = "IDLE"  # "ACTIVE" | "IDLE" | "PAUSED" | "OFFLINE"
    idle_seconds: float | None = None
    active_slots: int | None = None
    max_slots: int | None = None
    waiting_slots: int | None = None

    tok_s: float | None = None
    prefill_tok_s: float | None = None
    prefill_busy_pct: float = 0.0
    prefill_cuda_pct: float = 0.0
    prefill_mac_pct: float = 0.0
    sparkline: list[float] = dataclasses.field(default_factory=list)
    prefill_history: list[float] = dataclasses.field(default_factory=list)
    dspark_acc_history: list[float] = dataclasses.field(default_factory=list)
    spark_phases: list[tuple[str, float, float]] = dataclasses.field(default_factory=list)
    tape_samples: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    last_datum_age_s: float | None = None
    stalled: bool = False
    stall_detail: str = ""
    dspark_avg_accepted: float | None = None
    dspark_target_k: int | None = None
    dspark_calls: int | None = None
    link_cap_gbps: float | None = None
    host_link_label: str = ""
    ep_transport_label: str = ""
    poll_hz: float = 2.0
    activity_badge: str = ""
    cuda_device_label: str = ""
    metal_device_label: str = ""
    window_label: str = "3s avg"
    window_s: int = 3
    step_ms: float | None = None
    hidden_ms: float | None = None
    hidden_pct: float | None = None
    speedup_x: float | None = None
    windows_per_s: float | None = None

    has_step_timers: bool = False
    step_stale: bool = False  # step timers are the last decode window, not the current tick
    avg_rows: float | None = None
    avg_rpcs: float | None = None
    l0_to_k_ms: float = 0.0
    rtx_upper_ms: float = 0.0
    coord_shared_expert_ms: float | None = None
    exposed_wait_ms: float = 0.0
    lm_dspark_ms: float = 0.0
    serial_ms: float = 0.0
    actual_ms: float = 0.0
    mac_wall_ms: float = 0.0

    has_rpc: bool = False
    rpc_rtt_ms: float = 0.0
    rpc_recv_blocked_ms: float | None = None
    rpc_gpu_ms: float = 0.0
    rpc_worker_ms: float = 0.0
    rpc_wire_ms: float = 0.0
    wire_tx_gbps: float | None = None
    wire_rx_gbps: float | None = None
    schedule_family: str | None = None
    telemetry_version: int | None = None
    mac_avg_queue_wait_us: float | None = None
    mac_avg_inflight_rpcs: float | None = None
    mac_rdma_rtt_us: float | None = None

    residency: list[ResidencyRow] = dataclasses.field(default_factory=list)
    guards: list[GuardItem] = dataclasses.field(default_factory=list)
    sources: list[SourceStatus] = dataclasses.field(default_factory=list)
    caption: str = ""
    api_url: str = ""
    stats_url: str = ""
    tuning_loaded: bool | None = None
    execution_topology: str = "split"
    gate5: DagOccupancyData | None = dataclasses.field(default=None, repr=False, compare=False)

    def to_dict(self, tab="tape") -> dict[str, Any]:
        if tab == "gate5":
            data = self.gate5_data()
            return dict(tab=tab, model=data.model, mode=self.mode, state=self.state, gate5=dataclasses.asdict(data))
        result = dataclasses.asdict(self)
        result.pop("gate5")
        return result

    def gate5_data(self):
        data = self.gate5 or DagOccupancyData(mode=self.mode, model=self.model, issue="no decode evidence")
        if self.step_stale or self.activity_badge in ("PREFILL", "MIXED") or self.state in ("IDLE", "OFFLINE"):
            return DagOccupancyData(mode=self.mode, model=data.model, rig=data.rig, origin=data.origin, swap_mb=data.swap_mb,
                                    issue=data.issue or "no current decode window").explain()
        return dataclasses.replace(data, paused=True) if self.state == "PAUSED" else data


# =============================================================================
# Safe HTTP & Prometheus Helpers
# =============================================================================
class _SafeAuthRedirectHandler(HTTPRedirectHandler):
    """Strip Authorization header if a redirect changes scheme or host:port."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            orig_p = urlparse(req.full_url)
            new_p = urlparse(new_req.full_url)
            if (orig_p.scheme, orig_p.netloc) != (new_p.scheme, new_p.netloc):
                new_req.remove_header("Authorization")
                new_req.remove_header("authorization")
        return new_req


_HTTP_OPENER = build_opener(ProxyHandler({}), _SafeAuthRedirectHandler())
_MAX_HTTP_BODY_BYTES = 1 << 20  # 1 MiB bounded read cap
_CTRL_RX = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _sanitize_text(val: Any, max_len: int = 64) -> str:
    clean = _CTRL_RX.sub("", str(val or "")).strip()
    if len(clean) > max_len:
        return clean[: max(1, max_len - 1)].rstrip() + "…"
    return clean


def _http_headers(accept: str, api_key: str) -> dict[str, str]:
    hdrs = {"Accept": accept}
    key = (api_key or "").strip()
    if key and key.isascii() and "\r" not in key and "\n" not in key:
        hdrs["Authorization"] = f"Bearer {key}"
    return hdrs


def _monitor_json(text: str) -> Any:
    """Refuse ambiguous counter names and numbers that cannot safely enter a frame."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON field")
        return result

    def number(s):
        value = float(s)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    def integer(s):
        if len(s) > 309:
            raise ValueError("oversized integer")
        number(s)
        return int(s)

    return json.loads(text, object_pairs_hook=unique, parse_constant=number, parse_float=number, parse_int=integer)


def _read_replay(p: Path):
    return unpack_receipt(_monitor_json(p.read_text(encoding="utf-8")))


def http_get_json(url: str, *, api_key: str = "", timeout: float = 1.0) -> tuple[dict[str, Any] | None, str | None]:
    try:
        req = Request(url, headers=_http_headers("application/json", api_key))
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            if resp.status == 200:
                raw = resp.read(_MAX_HTTP_BODY_BYTES + 1)
                if len(raw) > _MAX_HTTP_BODY_BYTES:
                    return None, "response too large"
                try:
                    data = _monitor_json(raw.decode("utf-8"))
                except (ValueError, RecursionError, OverflowError):
                    return None, "invalid json"
                return (data, None) if isinstance(data, dict) else (None, "invalid json")
            return None, f"HTTP {resp.status}"
    except HTTPError as exc:
        return None, f"HTTP {exc.code}"
    except (URLError, TimeoutError, ValueError, OSError):
        return None, "unreachable"


def http_get_text(url: str, *, api_key: str = "", timeout: float = 1.0) -> tuple[str | None, str | None]:
    try:
        req = Request(url, headers=_http_headers("text/plain", api_key))
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            if resp.status == 200:
                raw = resp.read(_MAX_HTTP_BODY_BYTES + 1)
                if len(raw) > _MAX_HTTP_BODY_BYTES:
                    return None, "response too large"
                return raw.decode("utf-8", errors="replace"), None
            return None, f"HTTP {resp.status}"
    except HTTPError as exc:
        return None, f"HTTP {exc.code}"
    except (URLError, TimeoutError, ValueError, OSError):
        return None, "unreachable"


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse token/request counters & gauges from coordinator `/metrics`."""
    tf_out: dict[str, float] = {}
    vllm_out: dict[str, float] = {}
    tf_map = {
        "tensorfold:generation_tokens_total": "gen_total",
        "tensorfold:generation_tokens_running": "gen_running",
        "tensorfold:requests_running": "requests_running",
        "tensorfold:requests_waiting": "requests_waiting",
    }
    vllm_map = {
        "vllm:generation_tokens_total": "gen_total",
        "vllm:num_requests_running": "requests_running",
        "vllm:num_requests_waiting": "requests_waiting",
    }
    # Native counters count finished requests, and prefix_cache_* repeats the
    # same tokens. Use each unlabelled source once. A duplicate is ambiguous.
    activity_map = {
        "tensorfold:prompt_tokens_total": "prompt_tokens_total",
        "tensorfold:prompt_tokens_cached_total": "cached_tokens_total",
        "tensorfold:mtp_drafted_total": "draft_tokens_proposed",
        "tensorfold:mtp_accepted_total": "draft_tokens_accepted",
    }
    activity = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "{" in line:
            end = line.find("}")
            if end < 0:
                continue
            key = line[: line.find("{")].strip()
            rest = line[end + 1 :].strip().split()
            if not rest:
                continue
            val_tok = rest[0]
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            key, val_tok = parts[0], parts[1]
        if key in activity_map:
            alias = activity_map[key]
            if alias in activity or "{" in line or not re.fullmatch(r"[0-9]{1,20}", val_tok):
                activity[alias] = None
            else:
                activity[alias] = int(val_tok)
            continue
        if key in tf_map:
            bucket, alias = tf_out, tf_map[key]
        elif key in vllm_map:
            bucket, alias = vllm_out, vllm_map[key]
        else:
            continue
        try:
            val = float(val_tok)
        except ValueError:
            continue
        if math.isfinite(val):
            bucket[alias] = bucket.get(alias, 0.0) + val
    result = tf_out if tf_out else vllm_out
    result.update({k: v for k, v in activity.items() if v is not None})
    return result


def resolve_monitor_endpoints(
    *,
    coordinator: str | None = None,
    port: int | None = None,
    stats_port: int | None = None,
) -> tuple[str, str, str, int, int]:
    """Resolve `(api_health_url, api_metrics_url, stats_url, api_port, stats_port)`."""
    scheme = "http"
    host = "127.0.0.1"
    parsed_port: int | None = None
    if coordinator:
        raw = coordinator.strip()
        if "://" not in raw:
            # Handle bare IPv6 literals like "::1" cleanly
            if raw.count(":") > 1 and not raw.startswith("["):
                raw = f"http://[{raw}]"
            else:
                raw = f"http://{raw}"
        p = urlparse(raw)
        if p.scheme not in ("http", "https"):
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--coordinator URL scheme must be http or https (got {p.scheme!r}).",
            )
        scheme = p.scheme
        if not p.hostname:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --coordinator address: {coordinator!r}")
        host = p.hostname
        try:
            parsed_port = p.port
        except ValueError as exc:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid port in --coordinator {coordinator!r}: {exc}") from exc
    api_p = int(port) if port is not None else (parsed_port if parsed_port is not None else DEFAULT_API_PORT)
    if not (1 <= api_p <= 65535):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--port must be in 1..65535 (got {api_p}).")
    if stats_port is not None:
        st_p = int(stats_port)
        if not (1 <= st_p <= 65535):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--stats-port must be in 1..65535 (got {st_p}).")
    else:
        if api_p >= 65535:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--port {api_p} leaves no adjacent stats port; pass --stats-port explicitly.",
            )
        st_p = default_stats_port(api_p)
    fmt_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    api_base = urlunparse((scheme, f"{fmt_host}:{api_p}", "", "", "", ""))
    stats_base = urlunparse((scheme, f"{fmt_host}:{st_p}", "", "", "", ""))
    return f"{api_base}/health", f"{api_base}/metrics", f"{stats_base}/afd_stats", api_p, st_p


# =============================================================================
# Dedicated Binary Metal Worker Health Socket Client
# =============================================================================
def parse_worker_spec(spec: str, idx: int) -> tuple[str, str, int]:
    """Parse `[id=]host[:port]` into `(label, host, port)`."""
    raw = spec.strip()
    if not raw:
        raise HybridAFDError("ERR_INVALID_ARGS", "Empty --worker target.")
    if "=" in raw:
        label, addr = raw.split("=", 1)
        label = _sanitize_text(label, 12) or f"r{idx}"
    else:
        label, addr = f"r{idx}", raw
    addr = addr.strip()
    if addr.startswith("["):
        end = addr.find("]")
        if end < 0:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid IPv6 --worker address: {spec!r}")
        host = addr[1:end]
        rest = addr[end + 1 :]
        if rest:
            if not rest.startswith(":"):
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid IPv6 --worker port in {spec!r}")
            try:
                port = int(rest[1:])
            except ValueError as exc:
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --worker port in {spec!r}") from exc
        else:
            port = DEFAULT_WORKER_PORT
    elif addr.count(":") > 1:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"IPv6 --worker addresses must be bracketed (e.g. [::1]:{DEFAULT_WORKER_PORT}), got {spec!r}.",
        )
    elif ":" in addr:
        host, p_str = addr.rsplit(":", 1)
        try:
            port = int(p_str)
        except ValueError as exc:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --worker port in {spec!r}") from exc
    else:
        host, port = addr, DEFAULT_WORKER_PORT
    if not host or not (1 <= port <= 65535):
        raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --worker target: {spec!r}")
    return label, host, port


def parse_mac_health_body(body: bytes) -> dict[str, int]:
    """Decode the 144-byte `AFD_OP_HEALTH` payload (`<8I14Q`)."""
    if len(body) != MAC_HEALTH_SZ:
        raise ValueError(f"Expected {MAC_HEALTH_SZ} bytes, got {len(body)}")
    vals = struct.unpack(MAC_HEALTH_FMT, body)
    keys = (
        "status",
        "start_layer",
        "num_layers",
        "max_microbatches",
        "max_decode_rows",
        "max_prefill_rows",
        "simulate_256gb",
        "worker_pid",
        "metal_active_bytes",
        "metal_peak_bytes",
        "metal_limit_bytes",
        "phys_cur_bytes",
        "phys_peak_bytes",
        "phys_limit_bytes",
        "scratch_arena_bytes",
        "reserve_cap_bytes",
        "moe_calls",
        "moe_rows_total",
        "reserve_overflows",
        "max_mid_pass_growth",
        "total_gpu_us",
        "total_wall_us",
    )
    return dict(zip(keys, vals))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r <= 0:
            raise ConnectionError("EOF from Metal worker socket")
        got += r
    return bytes(buf)


class WorkerProbeClient:
    """Dedicated TCP client for `AFD_OP_HELLO`, one-shot `MODEL_INFO`/`WORKER_INFO`, and `HEALTH`."""

    def __init__(self, label: str, host: str, port: int, token: str = "") -> None:
        self.label = label
        self.host = host
        self.port = port
        self.token = token
        self._sock: socket.socket | None = None
        self._seq = 0
        self._backoff_s = 1.0
        self._next_try: float | None = None
        self.last_err: str | None = None
        self.model_info: dict[str, Any] = {}
        self.worker_info: dict[str, Any] = {}
        self.is_local_peer: bool = False
        self.is_loopback_peer: bool = False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self.is_local_peer = False
        self.is_loopback_peer = False

    def _rpc(self, s: socket.socket, op: int, payload: bytes = b"") -> tuple[int, bytes]:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        s.sendall(struct.pack(AFD_HDR_FMT, AFD_WIRE_MAGIC, op, 0, self._seq, len(payload)) + payload)
        rh = _recv_exact(s, AFD_HDR_SZ)
        magic, rop, _flags, _rseq, plen = struct.unpack(AFD_HDR_FMT, rh)
        if magic != AFD_WIRE_MAGIC or plen > AFD_MAX_CTRL_PAYLOAD:
            raise ValueError(f"Bad wire header: magic={magic:#x} op={rop} plen={plen}")
        body = _recv_exact(s, plen) if plen else b""
        return rop, body

    def _connect(self) -> socket.socket:
        s = socket.create_connection((self.host, self.port), timeout=0.35)
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(0.45)
            # 1. AFD_OP_HELLO
            rop, body = self._rpc(s, AFD_OP_HELLO, self.token.encode("utf-8"))
            if rop != AFD_OP_HELLO or len(body) < HELLO_RESP_SZ:
                raise ValueError(f"Unexpected HELLO reply op={rop} len={len(body)}")
            status, wire_ver = struct.unpack(HELLO_RESP_FMT, body[:HELLO_RESP_SZ])
            if status != 0:
                raise PermissionError(f"auth rejected (status={status})")
            if wire_ver != AFD_PROTO_VERSION:
                raise ValueError(f"protocol mismatch: worker v{wire_ver} != v{AFD_PROTO_VERSION}")
            # 2. One-shot AFD_OP_MODEL_INFO (op 6)
            try:
                rop6, body6 = self._rpc(s, AFD_OP_MODEL_INFO)
                if rop6 == AFD_OP_MODEL_INFO and len(body6) >= MODEL_INFO_SZ:
                    hd, idim, nexp, topk, tlay, fp4m, capf, wver = struct.unpack(MODEL_INFO_FMT, body6[:MODEL_INFO_SZ])
                    if wver != AFD_PROTO_VERSION:
                        raise ValueError(f"model_info protocol mismatch: v{wver}")
                    self.model_info = {
                        "hidden_dim": hd,
                        "inter_dim": idim,
                        "num_experts": nexp,
                        "topk": topk,
                        "total_layers": tlay,
                        "quant": FP4_MODE_NAMES.get(fp4m, f"mode_{fp4m}"),
                        "cap_flags": capf,
                        "probe_only": bool(capf & AFD_CAP_PROBE_ONLY),
                    }
            except ValueError:
                raise
            except Exception:
                pass
            # 3. One-shot AFD_OP_WORKER_INFO (op 7)
            if not self.model_info or (int(self.model_info.get("cap_flags", 0)) & AFD_CAP_WORKER_INFO):
                try:
                    rop7, body7 = self._rpc(s, AFD_OP_WORKER_INFO)
                    if rop7 == AFD_OP_WORKER_INFO and body7:
                        parsed = json.loads(body7.decode("utf-8", errors="replace"))
                        if isinstance(parsed, dict):
                            self.worker_info = parsed
                except Exception:
                    pass
            try:
                local_ip = s.getsockname()[0]
                peer_ip = s.getpeername()[0]
                self.is_local_peer = local_ip == peer_ip
                self.is_loopback_peer = _is_loopback_host(peer_ip)
            except OSError:
                self.is_local_peer = False
                self.is_loopback_peer = False
            return s
        except Exception:
            try:
                s.close()
            except OSError:
                pass
            raise

    def poll(self) -> tuple[dict[str, int] | None, str | None]:
        now = time.monotonic()
        if self._sock is None:
            if self._next_try is not None and now < self._next_try:
                return None, self.last_err or "backoff"
            try:
                self._sock = self._connect()
                self._backoff_s = 1.0
                self.last_err = None
            except Exception as exc:
                self.last_err = str(exc)
                self._next_try = now + self._backoff_s
                self._backoff_s = min(5.0, self._backoff_s * 1.8)
                return None, self.last_err
        try:
            rop, body = self._rpc(self._sock, AFD_OP_HEALTH)
            if rop != AFD_OP_HEALTH or len(body) != MAC_HEALTH_SZ:
                raise ValueError(f"Bad HEALTH reply op={rop} len={len(body)}")
            self.last_err = None
            return parse_mac_health_body(body), None
        except Exception as exc:
            self.close()
            self.last_err = str(exc)
            self._next_try = now + self._backoff_s
            self._backoff_s = min(5.0, self._backoff_s * 1.8)
            return None, self.last_err


# =============================================================================
# Local macOS Swap Guard (strictly local-only, never fake)
# =============================================================================
def read_local_macos_swap_mb() -> float | None:
    """Return macOS swap used in MiB ONLY when running locally on macOS; else None."""
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            timeout=0.5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        m = re.search(r"used\s*=\s*([0-9.]+)\s*([KMG]?)", proc.stdout)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2).upper()
        if unit == "G":
            return val * 1024.0
        if unit == "K":
            return val / 1024.0
        return val
    except Exception:
        return None


_FALLBACK_METAL_WORKER_NAMES = frozenset({
    "hybridafd-mac-worker",
    "hybridafd-mac-server",
})


def catalog_metal_worker_names() -> frozenset[str]:
    """Return the set of all Metal worker binary basenames defined in `models/catalog.json`."""
    names = set(_FALLBACK_METAL_WORKER_NAMES)
    try:
        cat = Catalog.load()
        workers = cat.metal_workers
        if isinstance(workers, dict):
            for entry in workers.values():
                if not isinstance(entry, dict):
                    continue
                rel = str(entry.get("install_relpath") or "").strip()
                if rel:
                    names.add(Path(rel).name)
    except Exception:
        pass
    return frozenset(names)


def local_mac_worker_pids(worker_names: frozenset[str] | None = None) -> set[int]:
    """Return PIDs of all running local HybridAFD Metal worker processes on macOS."""
    if sys.platform != "darwin":
        return set()
    targets = catalog_metal_worker_names() if worker_names is None else worker_names
    if not targets:
        return set()
    try:
        proc = subprocess.run(
            ["ps", "-axo", "pid=,comm="],
            capture_output=True,
            text=True,
            timeout=0.45,
            check=False,
        )
        if proc.returncode != 0:
            return set()
        pids: set[int] = set()
        for raw_line in proc.stdout.splitlines():
            parts = raw_line.strip().split(None, 1)
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if os.path.basename(parts[1].strip()) in targets:
                pids.add(pid)
        return pids
    except Exception:
        return set()


def has_local_mac_worker() -> bool:
    """Return True if any catalog HybridAFD Metal worker process is running on this macOS host."""
    return bool(local_mac_worker_pids())


# =============================================================================
# Delta Engine & Live Frame Assembly
# =============================================================================
# Raw monotonic counters only (excludes prefill-restored us_mac_wall/us_mac_gpu/us_wire_rtt/us_recv_blocked and derived us_overlap_saved)
_MONO_STAT_KEYS = (
    "window_calls",
    "window_rows",
    "pingpong_calls",
    "us_l0_to_k",
    "us_rtx_upper_only",
    "us_coord_shared_expert",
    "us_upper_total",
    "us_lm_head",
    "us_dspark",
    "wire_bytes_tx",
    "wire_bytes_rx",
)


def _as_float_opt(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _is_loopback_host(host: str | None) -> bool:
    h = (host or "").strip().strip("[]").lower()
    return h in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::") or h.startswith("127.")


def _is_loopback_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        return _is_loopback_host(urlparse(url).hostname)
    except Exception:
        return False


def _safe_write(stream: Any, text: str) -> None:
    try:
        stream.write(text)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        stream.write(text.encode(enc, errors="replace").decode(enc, errors="replace"))


def _num(d: dict[str, Any] | None, key: str, default: float = 0.0) -> float:
    if not isinstance(d, dict):
        return default
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return default
    fv = float(v)
    return fv if math.isfinite(fv) else default


def _int_opt(d: dict[str, Any] | None, key: str) -> int | None:
    if not isinstance(d, dict):
        return None
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    if not math.isfinite(fv):
        return None
    return int(fv)


def _stats_reset_detected(base: dict[str, Any], cur: dict[str, Any]) -> bool:
    for k in _MONO_STAT_KEYS:
        if k in base and k in cur and _num(cur, k) < _num(base, k):
            return True
    return False


def _fmt_bytes_short(b: float) -> str:
    if b <= 0:
        return "0 B"
    if b < 1024:
        return f"{int(b)} B"
    if b < 1024 * 1024:
        return f"{b / 1024:.1f} KiB"
    return f"{b / (1024 * 1024):.1f} MiB"


def _catalog_model_meta(slug: str | None) -> dict[str, Any]:
    if not slug:
        return {}
    try:
        cat = Catalog.load()
        m = cat.get_model(slug)
        return dict(m) if isinstance(m, dict) else {}
    except Exception:
        return {}


class MonitorEngine:
    """Stateful delta/windowing engine building Horizon `MonitorFrame` snapshots."""

    def __init__(
        self,
        *,
        model_slug: str | None = None,
        window_s: int = 3,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL,
        api_url: str = "",
        stats_url: str = "",
        swap_probe_fn: Callable[[], float | None] | None = None,
        local_is_rig_mac: bool | None = None,
        local_swap_mode: str = "auto",
        local_worker_probe_fn: Callable[[], bool] | None = None,
        standalone: bool = False,
    ) -> None:
        self.model_slug = model_slug
        self.model_meta = _catalog_model_meta(model_slug)
        self.standalone = bool(standalone)
        self.window_s = window_s if window_s in WINDOW_CHOICES else 3
        self.poll_interval_s = max(MIN_POLL_INTERVAL, min(MAX_POLL_INTERVAL, float(poll_interval_s)))
        self.poll_hz = round(1.0 / self.poll_interval_s, 2)
        self.api_url = api_url
        self.stats_url = stats_url
        self._explicit_rig_mac = local_is_rig_mac
        self.local_swap_mode = local_swap_mode if local_swap_mode in ("auto", "on", "off") else "auto"
        self._swap_probe_fn = read_local_macos_swap_mb if swap_probe_fn is None else swap_probe_fn
        self._custom_local_worker_probe = local_worker_probe_fn is not None
        self._local_worker_probe_fn = has_local_mac_worker if local_worker_probe_fn is None else local_worker_probe_fn
        self._samples: collections.deque[dict[str, Any]] = collections.deque(maxlen=130)
        self._tok_history: collections.deque[float] = collections.deque(maxlen=64)
        self._prefill_history: collections.deque[float] = collections.deque(maxlen=64)
        self._acc_history: collections.deque[float] = collections.deque(maxlen=64)
        self._tape: collections.deque[TapePollSample] = collections.deque(maxlen=TAPE_COLS)
        self._last_datum_mono: float | None = None
        self._last_active_mono: float | None = None
        self._last_active_frame: MonitorFrame | None = None
        self._last_clean_mac: dict[str, Any] | None = None
        self._mac_hold_ticks: int = 0
        self._last_swap_mono: float | None = None
        self._cached_swap_mb: float | None = None
        self._cached_local_worker: bool = False
        self._cached_local_worker_pids: set[int] = set()
        self._prev_raw_gen_tokens: float | None = None
        self._prev_gen_total: float | None = None
        self._mono_gen_tokens: float = 0.0
        self._pending_dip_tokens: float = 0.0
        self._pending_dip_mono: float | None = None

    def cycle_window(self) -> int:
        idx = WINDOW_CHOICES.index(self.window_s) if self.window_s in WINDOW_CHOICES else 1
        self.window_s = WINDOW_CHOICES[(idx + 1) % len(WINDOW_CHOICES)]
        return self.window_s

    def _pick_baseline(self, now: float, cur_stats: dict[str, Any] | None) -> dict[str, Any] | None:
        if len(self._samples) < 2:
            return None
        target_t = now - float(self.window_s)
        candidates = [s for s in self._samples if s["t"] < now]
        if not candidates:
            return None
        # Prefer samples that actually have stats and exclude confirmed mid-prefill unwound spikes.
        if cur_stats is not None:
            valid_stats = [
                s for s in candidates
                if isinstance(s.get("stats"), dict)
                and not _stats_reset_detected(s["stats"], cur_stats)
                and not s.get("unwound_spike")
            ]
            if not valid_stats:
                return None
            # Prefer a non-prefill-bumped baseline if one exists near target_t; never drift
            # far outside the requested window under sustained completed-prefill churn.
            near_limit = max(2.0, float(self.window_s) * 0.5)
            near_clean = [
                s for s in valid_stats
                if not s.get("prefill_bumped") and abs(s["t"] - target_t) <= near_limit
            ]
            pool = near_clean or valid_stats
        else:
            pool = candidates
        return min(pool, key=lambda s: abs(s["t"] - target_t))

    def ingest(
        self,
        *,
        now_mono: float,
        stats: dict[str, Any] | None,
        stats_ok: bool,
        health: dict[str, Any] | None,
        api_ok: bool,
        metrics: dict[str, float] | None,
        workers: dict[str, dict[str, Any]],
        worker_meta: dict[str, dict[str, Any]] | None = None,
        paused: bool = False,
        once_mode: bool = False,
        has_local_worker_socket: bool = False,
        stats_err: str | None = None,
    ) -> MonitorFrame:
        # Inspect preceding stats samples for mid-prefill bump/unwind before appending.
        prev_sample_with_stats: dict[str, Any] | None = None
        for s in reversed(self._samples):
            if isinstance(s.get("stats"), dict):
                prev_sample_with_stats = s
                break
        cur_prefill_bumped = False
        cur_mac_unwound = False
        if isinstance(stats, dict) and prev_sample_with_stats is not None:
            prev_st = prev_sample_with_stats["stats"]
            if not _stats_reset_detected(prev_st, stats):
                if _num(stats, "prefill_calls") > _num(prev_st, "prefill_calls"):
                    cur_prefill_bumped = True
                cur_mw = _num(stats, "us_mac_wall")
                cur_wr = _num(stats, "us_wire_rtt")
                cur_rb = _num(stats, "us_recv_blocked")
                if (
                    cur_mw < _num(prev_st, "us_mac_wall")
                    or cur_wr < _num(prev_st, "us_wire_rtt")
                    or cur_rb < _num(prev_st, "us_recv_blocked")
                ):
                    cur_mac_unwound = True
                # Retroactively poison any prior non-reset sample whose Mac/wire counters exceed
                # the current sample (handles both single-tick and multi-tick mid-prefill spikes).
                for s in reversed(self._samples):
                    st_old = s.get("stats")
                    if not isinstance(st_old, dict):
                        continue
                    if _stats_reset_detected(st_old, stats):
                        break
                    if (
                        _num(st_old, "us_mac_wall") > cur_mw
                        or _num(st_old, "us_wire_rtt") > cur_wr
                        or _num(st_old, "us_recv_blocked") > cur_rb
                    ):
                        s["unwound_spike"] = True

        # Maintain a credit-aware monotone generation token counter from (gen_total + gen_running).
        # TensorFold drops a finished stream from gen_running (lane_host_run) before the HTTP thread
        # credits gen_total in its defer. A scrape in that gap sees a transient dip followed by a
        # gen_total jump: remembering the dip for up to 2s and absorbing the late gen_total credit
        # prevents both 0.0 window poisoning and double-counting finished replies.
        cur_mono_gen: float | None = None
        if isinstance(metrics, dict):
            gt = metrics.get("gen_total")
            gr = metrics.get("gen_running")
            if gt is not None or gr is not None:
                gt_val = float(gt) if gt is not None else 0.0
                raw_gen = gt_val + (float(gr) if gr is not None else 0.0)
                if self._prev_raw_gen_tokens is not None:
                    if self._pending_dip_mono is not None and (now_mono - self._pending_dip_mono) > 2.0:
                        self._pending_dip_tokens = 0.0
                        self._pending_dip_mono = None
                    if self._prev_gen_total is not None and gt is not None and gt_val < self._prev_gen_total:
                        # Coordinator restart / counter reset: rebaseline cleanly.
                        self._pending_dip_tokens = 0.0
                        self._pending_dip_mono = None
                    else:
                        step_delta = raw_gen - self._prev_raw_gen_tokens
                        d_total = (
                            (gt_val - self._prev_gen_total)
                            if (self._prev_gen_total is not None and gt is not None)
                            else 0.0
                        )
                        if step_delta < 0.0:
                            self._pending_dip_tokens += -step_delta
                            self._pending_dip_mono = now_mono
                        elif step_delta > 0.0:
                            if self._pending_dip_tokens > 0.0 and d_total > 0.0:
                                absorbed = min(self._pending_dip_tokens, d_total, step_delta)
                                step_delta -= absorbed
                                self._pending_dip_tokens -= absorbed
                                if self._pending_dip_tokens <= 1e-9:
                                    self._pending_dip_tokens = 0.0
                                    self._pending_dip_mono = None
                            if step_delta > 0.0:
                                self._mono_gen_tokens += step_delta
                self._prev_raw_gen_tokens = raw_gen
                if gt is not None:
                    self._prev_gen_total = gt_val
                cur_mono_gen = self._mono_gen_tokens

        self._samples.append({
            "t": now_mono,
            "stats": stats,
            "stats_ok": stats_ok,
            "health": health,
            "metrics": metrics,
            "mono_gen": cur_mono_gen,
            "workers": {k: dict(v) for k, v in workers.items() if v},
            "prefill_bumped": cur_prefill_bumped,
            "unwound_spike": False,
        })
        base = None if once_mode else self._pick_baseline(now_mono, stats)
        dt_s = max(1e-6, now_mono - base["t"]) if base is not None else 0.0

        # Resolve model / layers / TP / EP / drafter from catalog + worker_info + stats
        wmeta = worker_meta or {}
        ep_world = 1
        total_layers: int | None = _int_opt(self.model_meta, "layers")
        tuning_loaded: bool | None = None
        for wm in wmeta.values():
            if not isinstance(wm, dict):
                continue
            mi = wm.get("model_info") if isinstance(wm.get("model_info"), dict) else {}
            wi = wm.get("worker_info") if isinstance(wm.get("worker_info"), dict) else {}
            tl_mi = _int_opt(mi, "total_layers")
            if tl_mi is not None and tl_mi > 0:
                total_layers = tl_mi
            ep_wi = _int_opt(wi, "ep_world")
            if ep_wi is not None and ep_wi > 0:
                ep_world = max(ep_world, ep_wi)
            if "tuning_loaded" in wi:
                tuning_loaded = bool(wi["tuning_loaded"])
        if len(workers) >= 2:
            ep_world = max(ep_world, len(workers))
        if isinstance(stats, dict) and str(stats.get("link_topology") or "").strip().lower() in (
            "dual_10gbe_striped",
            "dual_25gbe_striped",
            "dual_100gbe_striped",
            "dual_40g_usb4",
        ):
            ep_world = max(ep_world, 2)

        local_layers = _int_opt(stats, "local_layers")
        if local_layers is None:
            for wh in workers.values():
                sl_v = _int_opt(wh, "start_layer") if isinstance(wh, dict) else None
                if sl_v is not None and sl_v >= 0:
                    local_layers = sl_v
                    break
        if total_layers is None and isinstance(stats, dict):
            tl_st = _int_opt(stats, "total_layers")
            if tl_st is not None and tl_st > 0:
                total_layers = tl_st
        if total_layers is None and local_layers is not None:
            for wh in workers.values():
                nl_v = _int_opt(wh, "num_layers") if isinstance(wh, dict) else None
                if nl_v is not None and nl_v > 0:
                    total_layers = local_layers + nl_v
                    break

        gpu_totals = stats.get("gpu_vram_total_bytes") if isinstance(stats, dict) else None
        gpu_useds = stats.get("gpu_vram_used_bytes") if isinstance(stats, dict) else None
        tp_size = 1
        if isinstance(gpu_totals, list):
            active_gpus = sum(1 for x in gpu_totals if (_as_float_opt(x) or 0.0) > 0.0)
            if active_gpus >= 1:
                tp_size = active_gpus

        drafter_label: str | None = None
        ds_blk = _int_opt(stats, "dspark_block")
        active_dr = str(stats.get("active_drafter") or "").strip().lower() if isinstance(stats, dict) else ""
        if active_dr == "dflash2":
            drafter_label = "DFlash2"
        elif active_dr == "mtp1":
            drafter_label = "MTP-1"
        elif active_dr == "none":
            drafter_label = None
        elif ds_blk is not None and ds_blk > 0:
            drafter_label = f"DSpark-{ds_blk}"
        elif isinstance(self.model_meta.get("drafter"), dict):
            dname = str(self.model_meta["drafter"].get("name") or "").strip()
            if dname:
                drafter_label = dname.replace("Adaptive ", "")

        model_name = _sanitize_text(self.model_slug or str(self.model_meta.get("slug") or ""), 36)
        if not model_name and isinstance(stats, dict) and stats.get("model"):
            model_name = _sanitize_text(stats["model"], 36)
        if not model_name and isinstance(health, dict) and health.get("model"):
            model_name = _sanitize_text(health["model"], 36)
        if not model_name:
            model_name = "hybridafd"

        # Active / waiting slots & live tok/s + prefill tok/s (prefer /health, fallback to /metrics delta)
        # Note: TensorFold /health `connections` = running + waiting; subtract waiting to avoid double-counting.
        active_slots: int | None = None
        waiting_slots: int | None = None
        max_slots = _int_opt(stats, "max_slots")
        tok_s: float | None = None
        prefill_tok_s: float | None = None
        if isinstance(health, dict):
            live_obj = health.get("live") if isinstance(health.get("live"), dict) else health
            raw_tps = live_obj.get("decode_tokens_per_second") if isinstance(live_obj, dict) else None
            if isinstance(raw_tps, (int, float)) and not isinstance(raw_tps, bool) and math.isfinite(raw_tps):
                tok_s = max(0.0, float(raw_tps))
            raw_ptps = live_obj.get("prefill_tokens_per_second") if isinstance(live_obj, dict) else None
            if isinstance(raw_ptps, (int, float)) and not isinstance(raw_ptps, bool) and math.isfinite(raw_ptps):
                prefill_tok_s = max(0.0, float(raw_ptps))
            for k in ("waiting", "requests_waiting"):
                v = health.get(k) if k in health else (live_obj.get(k) if isinstance(live_obj, dict) else None)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    waiting_slots = max(0, int(v))
                    break
            for k in ("active_slots", "requests_running", "connections"):
                v = health.get(k) if k in health else (live_obj.get(k) if isinstance(live_obj, dict) else None)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    if k == "connections":
                        active_slots = max(0, int(v) - (waiting_slots or 0))
                    else:
                        active_slots = max(0, int(v))
                    break
        if isinstance(metrics, dict):
            if active_slots is None and "requests_running" in metrics:
                active_slots = int(metrics["requests_running"])
            if waiting_slots is None and "requests_waiting" in metrics:
                waiting_slots = int(metrics["requests_waiting"])
            if tok_s is None and cur_mono_gen is not None and base is not None and dt_s > 0:
                base_mono = base.get("mono_gen")
                if isinstance(base_mono, (int, float)):
                    dgen = cur_mono_gen - float(base_mono)
                    if dgen <= 0.0:
                        tok_s = 0.0
                    else:
                        tok_s = dgen / dt_s

        # Step timing & RPC decomposition (detect deepseek us_* timers strictly by key presence!)
        has_step_timers = isinstance(stats, dict) and ("us_l0_to_k" in stats and "us_upper_total" in stats)
        has_rpc = False
        window_label = "lifetime mean" if (once_mode or base is None) else f"{self.window_s}s avg"
        d_windows = 0.0
        step_ms: float | None = None
        hidden_ms: float | None = None
        hidden_pct: float | None = None
        speedup_x: float | None = None
        windows_per_s: float | None = None
        avg_rows: float | None = None
        avg_rpcs: float | None = None
        l0_ms = rtx_up_ms = wait_ms = lm_dsp_ms = serial_ms = actual_ms = mac_wall_ms = 0.0
        coord_shared_expert_ms: float | None = None
        rpc_rtt_ms = rpc_gpu_ms = rpc_worker_ms = rpc_wire_ms = 0.0
        rpc_recv_blocked_ms: float | None = None
        wire_tx_gbps: float | None = None
        wire_rx_gbps: float | None = None
        schedule_family: str | None = (
            str(stats.get("schedule_family")).strip() or None
            if isinstance(stats, dict) and isinstance(stats.get("schedule_family"), str)
            else None
        )
        telemetry_version: int | None = _int_opt(stats, "telemetry_version") if isinstance(stats, dict) else None
        wi_stats = stats.get("worker_info") if isinstance(stats, dict) and isinstance(stats.get("worker_info"), dict) else None
        mac_avg_queue_wait_us = _as_float_opt(wi_stats.get("avg_queue_wait_us")) if wi_stats else None
        mac_avg_inflight_rpcs = _as_float_opt(wi_stats.get("avg_inflight_rpcs")) if wi_stats else None
        mac_rdma_rtt_us = _as_float_opt(wi_stats.get("rdma_rtt_us")) if wi_stats else None

        # Never silently invent remote layer count when total_layers is unknown.
        remote_layers: int | None = None
        if isinstance(stats, dict) and _int_opt(stats, "remote_layers") not in (None, 0):
            rl_v = _int_opt(stats, "remote_layers")
            if rl_v is not None and rl_v > 0:
                remote_layers = rl_v
        if remote_layers is None and total_layers is not None and local_layers is not None and total_layers > local_layers:
            remote_layers = total_layers - local_layers

        b_st = base["stats"] if (base is not None and isinstance(base.get("stats"), dict)) else None
        if has_step_timers and isinstance(stats, dict):
            def _delta(k: str) -> float:
                cur_v = _num(stats, k)
                if b_st is None:
                    return cur_v
                return max(0.0, cur_v - _num(b_st, k))

            d_windows = _delta("window_calls")
            if dt_s > 0 and b_st is not None:
                windows_per_s = d_windows / dt_s
                wire_tx_gbps = (_delta("wire_bytes_tx") * 8.0) / (dt_s * 1e9)
                wire_rx_gbps = (_delta("wire_bytes_rx") * 8.0) / (dt_s * 1e9)

            # Bounded hold (<= 2 ticks) ONLY when the current endpoint sample itself is suspect
            # (prefill_calls advanced vs immediately preceding sample, or Mac counters unwound below baseline).
            # Under sustained completed-prefill churn, after 2 ticks non-unwound deltas resume tracking live truth.
            base_mac_unwound = b_st is not None and (
                _num(stats, "us_mac_wall") < _num(b_st, "us_mac_wall")
                or _num(stats, "us_wire_rtt") < _num(b_st, "us_wire_rtt")
                or _num(stats, "us_recv_blocked") < _num(b_st, "us_recv_blocked")
            )
            endpoint_suspect = (b_st is not None) and (cur_prefill_bumped or base_mac_unwound)
            if endpoint_suspect:
                self._mac_hold_ticks += 1
            else:
                self._mac_hold_ticks = 0

            # Hold for at most 2 consecutive ticks; if counters actually unwound below baseline beyond hold, emit None (—).
            should_hold = endpoint_suspect and (self._mac_hold_ticks <= 2) and (self._last_clean_mac is not None)
            mac_invalid = base_mac_unwound and not should_hold

            if d_windows > 0:
                div = d_windows * 1000.0  # us -> ms per window
                l0_ms = _delta("us_l0_to_k") / div
                rtx_up_ms = _delta("us_rtx_upper_only") / div
                if "us_coord_shared_expert" in stats:
                    coord_shared_expert_ms = _delta("us_coord_shared_expert") / div
                upper_tot_ms = _delta("us_upper_total") / div
                wait_ms = max(0.0, upper_tot_ms - rtx_up_ms)
                lm_dsp_ms = (_delta("us_lm_head") + _delta("us_dspark")) / div
                actual_ms = l0_ms + rtx_up_ms + wait_ms + lm_dsp_ms
                step_ms = actual_ms
                avg_rows = _delta("window_rows") / d_windows

                if should_hold and self._last_clean_mac is not None:
                    cm = self._last_clean_mac
                    hidden_ms = cm["hidden_ms"]
                    mac_wall_ms = cm["mac_wall_ms"]
                    hidden_pct = cm["hidden_pct"]
                    serial_ms = actual_ms + (hidden_ms or 0.0)
                    speedup_x = (serial_ms / actual_ms) if actual_ms > 0 else None
                    avg_rpcs = cm["avg_rpcs"]
                    has_rpc = cm["has_rpc"]
                    rpc_rtt_ms = cm["rpc_rtt_ms"]
                    rpc_recv_blocked_ms = cm.get("rpc_recv_blocked_ms")
                    rpc_gpu_ms = cm["rpc_gpu_ms"]
                    rpc_worker_ms = cm["rpc_worker_ms"]
                    rpc_wire_ms = cm["rpc_wire_ms"]
                elif mac_invalid:
                    # Unwound baseline without a valid bounded hold: show honest uncomputed Mac/RPC metrics (never freeze stale).
                    hidden_ms = None
                    mac_wall_ms = 0.0
                    hidden_pct = None
                    serial_ms = actual_ms
                    speedup_x = None
                    avg_rpcs = None
                    has_rpc = False
                    rpc_recv_blocked_ms = None
                else:
                    hidden_ms = _delta("us_overlap_saved") / div
                    mac_wall_ms = _delta("us_mac_wall") / div
                    mac_gpu_sum = _delta("us_mac_gpu") / div
                    wire_rtt_sum = _delta("us_wire_rtt") / div
                    serial_ms = actual_ms + hidden_ms
                    if mac_wall_ms > 0:
                        hidden_pct = (hidden_ms / mac_wall_ms) * 100.0
                    elif b_st is None and "overlap_hidden_ratio" in stats:
                        hidden_pct = _num(stats, "overlap_hidden_ratio") * 100.0
                    if actual_ms > 0:
                        speedup_x = serial_ms / actual_ms
                    if remote_layers is not None and remote_layers > 0:
                        d_pp = _delta("pingpong_calls")
                        tot_rpcs = (d_pp * 2.0 + max(0.0, d_windows - d_pp)) * float(remote_layers)
                        avg_rpcs = tot_rpcs / d_windows if d_windows > 0 else float(remote_layers)
                        if avg_rpcs > 0 and wire_rtt_sum > 0:
                            has_rpc = True
                            rpc_rtt_ms = wire_rtt_sum / avg_rpcs
                            if "us_recv_blocked" in stats:
                                rpc_recv_blocked_ms = (_delta("us_recv_blocked") / div) / avg_rpcs
                            rpc_gpu_ms = min(rpc_rtt_ms, mac_gpu_sum / avg_rpcs)
                            rpc_worker_ms = max(0.0, min(rpc_rtt_ms - rpc_gpu_ms, (mac_wall_ms - mac_gpu_sum) / avg_rpcs))
                            rpc_wire_ms = max(0.0, rpc_rtt_ms - rpc_gpu_ms - rpc_worker_ms)
                    # Seed _last_clean_mac ONLY from a real windowed delta (never from no-baseline/lifetime sample!).
                    if b_st is not None and not endpoint_suspect and not cur_mac_unwound:
                        self._last_clean_mac = {
                            "hidden_ms": hidden_ms,
                            "mac_wall_ms": mac_wall_ms,
                            "hidden_pct": hidden_pct,
                            "avg_rpcs": avg_rpcs,
                            "has_rpc": has_rpc,
                            "rpc_rtt_ms": rpc_rtt_ms,
                            "rpc_recv_blocked_ms": rpc_recv_blocked_ms,
                            "rpc_gpu_ms": rpc_gpu_ms,
                            "rpc_worker_ms": rpc_worker_ms,
                            "rpc_wire_ms": rpc_wire_ms,
                        }
        elif isinstance(stats, dict):
            # Thin stats_schema: 1 fallback (non-DeepSeek models without us_* timers)
            avg_rtt_us = _num(stats, "avg_decode_wire_rtt_us", 0.0)
            avg_gpu_us = _num(stats, "avg_decode_mac_gpu_us", 0.0)
            if avg_rtt_us > 0:
                has_rpc = True
                rpc_rtt_ms = avg_rtt_us / 1000.0
                if "avg_decode_recv_blocked_us" in stats:
                    rpc_recv_blocked_ms = _num(stats, "avg_decode_recv_blocked_us", 0.0) / 1000.0
                rpc_gpu_ms = min(rpc_rtt_ms, avg_gpu_us / 1000.0)
                rpc_worker_ms = 0.0
                rpc_wire_ms = max(0.0, rpc_rtt_ms - rpc_gpu_ms)

        # Fallback RPC metrics from dedicated worker AFD_OP_HEALTH if coordinator lacks them
        if not has_rpc and workers:
            b_workers = base.get("workers", {}) if base is not None else {}
            tot_calls = 0.0
            tot_gpu = 0.0
            tot_wall = 0.0
            for wid, wh in workers.items():
                if not isinstance(wh, dict) or not wh:
                    continue
                bw = b_workers.get(wid) if isinstance(b_workers, dict) else None
                w_calls, b_calls = _num(wh, "moe_calls", 0.0), _num(bw, "moe_calls", 0.0)
                w_gpu, b_gpu = _num(wh, "total_gpu_us", 0.0), _num(bw, "total_gpu_us", 0.0)
                w_wall, b_wall = _num(wh, "total_wall_us", 0.0), _num(bw, "total_wall_us", 0.0)
                dc = max(0.0, w_calls - b_calls) if (isinstance(bw, dict) and w_calls >= b_calls) else w_calls
                dg = max(0.0, w_gpu - b_gpu) if (isinstance(bw, dict) and w_gpu >= b_gpu) else w_gpu
                dw = max(0.0, w_wall - b_wall) if (isinstance(bw, dict) and w_wall >= b_wall) else w_wall
                tot_calls += dc
                tot_gpu += dg
                tot_wall += dw
            if tot_calls > 0:
                has_rpc = True
                rpc_gpu_ms = (tot_gpu / tot_calls) / 1000.0
                rpc_rtt_ms = max(rpc_gpu_ms, (tot_wall / tot_calls) / 1000.0)
                rpc_worker_ms = max(0.0, rpc_rtt_ms - rpc_gpu_ms)
                rpc_wire_ms = 0.0

        # Per-tick prefill busy % (0..100%), DSpark acceptance, and link capacity
        # Only compute prefill_busy_pct from measured us_prefill_* deltas when those counters exist;
        # never override a measured zero delta or synthesize a floor from a potentially stale /health rate.
        prefill_busy_pct = 0.0
        prefill_cuda_pct = 0.0
        prefill_mac_pct = 0.0
        has_prefill_timers = isinstance(stats, dict) and ("us_prefill_lower" in stats or "us_prefill_upper_rtx" in stats)
        if has_prefill_timers and isinstance(stats, dict) and prev_sample_with_stats is not None:
            prev_st = prev_sample_with_stats["stats"]
            dt_tick = max(1e-6, now_mono - float(prev_sample_with_stats["t"]))
            if not _stats_reset_detected(prev_st, stats):
                d_pre_cuda_us = (
                    max(0.0, _num(stats, "us_prefill_lower") - _num(prev_st, "us_prefill_lower"))
                    + max(0.0, _num(stats, "us_prefill_upper_rtx") - _num(prev_st, "us_prefill_upper_rtx"))
                )
                d_pre_mac_us = max(0.0, _num(stats, "us_prefill_mac_rpc") - _num(prev_st, "us_prefill_mac_rpc"))
                d_pre_us = d_pre_cuda_us + d_pre_mac_us
                if d_pre_us > 0:
                    prefill_busy_pct = min(100.0, (d_pre_us / (dt_tick * 1e6)) * 100.0)
                    prefill_cuda_pct = prefill_busy_pct * (d_pre_cuda_us / d_pre_us)
                    prefill_mac_pct = prefill_busy_pct * (d_pre_mac_us / d_pre_us)
        elif not has_prefill_timers and (active_slots or 0) > 0 and (prefill_tok_s or 0.0) > 1.0:
            prefill_busy_pct = min(100.0, (prefill_tok_s or 0.0) / 150.0)
            prefill_cuda_pct = prefill_busy_pct * 0.6
            prefill_mac_pct = prefill_busy_pct * 0.4

        dspark_calls = _int_opt(stats, "dspark_calls")
        dspark_target_k = _int_opt(stats, "dspark_block") or _int_opt(stats, "dspark_last_target_k")
        if dspark_target_k is None and isinstance(self.model_meta.get("drafter"), dict):
            dspark_target_k = _int_opt(self.model_meta["drafter"], "block")
        dspark_avg_accepted: float | None = None
        if isinstance(stats, dict) and "dspark_avg_accepted" in stats:
            raw_acc = stats.get("dspark_avg_accepted")
            if isinstance(raw_acc, (int, float)) and not isinstance(raw_acc, bool) and math.isfinite(float(raw_acc)):
                if dspark_calls is None or dspark_calls > 0 or float(raw_acc) > 0:
                    dspark_avg_accepted = max(0.0, float(raw_acc))
        link_topo = str(stats.get("link_topology") or "").strip().lower() if isinstance(stats, dict) else ""
        explicit_gbps = _as_float_opt(stats.get("link_gbps")) if isinstance(stats, dict) else None
        link_cap_gbps: float | None = explicit_gbps if (explicit_gbps is not None and explicit_gbps > 0.0) else None
        ep_transport_label = ""
        if "dual_100gbe" in link_topo:
            link_cap_gbps = link_cap_gbps or 200.0
            ep_transport_label = "Dual 100GbE"
        elif "100gbe" in link_topo:
            link_cap_gbps = link_cap_gbps or 100.0
        elif "dual_40g" in link_topo:
            link_cap_gbps = link_cap_gbps or 80.0
            ep_transport_label = "Dual 40G USB4"
        elif "40g" in link_topo or "usb4" in link_topo:
            link_cap_gbps = link_cap_gbps or 40.0
        elif "dual_25gbe" in link_topo:
            link_cap_gbps = link_cap_gbps or 50.0
            ep_transport_label = "Dual 25GbE"
        elif "25gbe" in link_topo:
            link_cap_gbps = link_cap_gbps or 25.0
        elif "dual_10gbe_striped" in link_topo:
            # Engine enum covers dual-10GbE, dual-25GbE, dual-100GbE, and dual-USB4 striped links; don't guess speed.
            if link_cap_gbps is not None and link_cap_gbps >= 90.0:
                ep_transport_label = "Dual 100GbE"
            elif link_cap_gbps is not None and 20.0 <= link_cap_gbps < 35.0:
                ep_transport_label = "Dual 25GbE"
            else:
                ep_transport_label = "Dual striped"
        elif "dual_10gbe" in link_topo:
            link_cap_gbps = link_cap_gbps or 20.0
            ep_transport_label = "Dual 10GbE"
        elif _LINK_2P5_RX.search(link_topo):
            link_cap_gbps = link_cap_gbps or 2.5
        elif "tcp_10gbe" in link_topo:
            link_cap_gbps = link_cap_gbps or 10.0
        # Note: engine's generic `single_10gbe` enum covers 2.5GbE, 10GbE, 25GbE, 100GbE, and USB4 40G alike,
        # so leave `link_cap_gbps = None` unless `stats.link_gbps` was reported (renders neutral "link" instead of fabricating "10GbE").

        # State determination (never infer ACTIVE from cumulative lifetime window_calls when b_st is None!)
        is_online = stats_ok or api_ok or any(bool(v) for v in workers.values())
        is_active = (
            (d_windows > 0 and b_st is not None and not once_mode)
            or ((active_slots or 0) > 0)
            or ((tok_s or 0.0) > 0.1)
            or (has_prefill_timers and prefill_busy_pct >= 2.0)
        )
        if paused:
            state = "PAUSED"
        elif not is_online:
            state = "OFFLINE"
        elif is_active:
            state = "ACTIVE"
            self._last_active_mono = now_mono
        else:
            state = "IDLE"

        if state == "IDLE":
            tok_s = 0.0
            prefill_tok_s = 0.0  # a stale /health prefill rate is not activity
            prefill_busy_pct = 0.0
        activity_badge = ""
        if state == "ACTIVE":
            if prefill_busy_pct >= 2.0 and (tok_s or 0.0) <= 0.5:
                activity_badge = "PREFILL"
            elif prefill_busy_pct >= 2.0:
                activity_badge = "MIXED"
            else:
                activity_badge = "DECODE"

        self._tok_history.append(tok_s if tok_s is not None else 0.0)
        self._prefill_history.append(prefill_busy_pct)
        self._acc_history.append(dspark_avg_accepted if dspark_avg_accepted is not None else 0.0)

        # Record 60-slot per-poll tape sample (distinguishing answered 0 vs missed/owed poll)
        missing_workers = [wid.upper() if re.fullmatch(r"r\d+", wid) else wid for wid, wh in workers.items() if not wh]
        worker_down = bool(missing_workers)
        poll_answered = bool(stats_ok or api_ok) and not (
            worker_down and (active_slots or 0) > 0 and (tok_s or 0.0) <= 0.0 and prefill_busy_pct < 2.0
        )
        poll_stalled = (not poll_answered) and (
            (active_slots or 0) > 0 or (self._last_datum_mono is not None and state != "IDLE")
        )
        stall_detail = ""
        if poll_stalled:
            if missing_workers:
                stall_detail = f"{missing_workers[0]} not answering"
            elif not stats_ok and not api_ok:
                stall_detail = "coordinator not answering"
            else:
                stall_detail = "decode stalled"

        wire_gbps = max(wire_tx_gbps or 0.0, wire_rx_gbps or 0.0)
        tape_sample = TapePollSample(
            timestamp=now_mono,
            tok_s=(tok_s if (poll_answered and state == "ACTIVE" and tok_s is not None and tok_s > 0.0) else None),
            prefill_tok_s=(prefill_tok_s if (poll_answered and prefill_busy_pct >= 2.0) else None),
            prefill_busy_pct=(prefill_busy_pct if poll_answered else 0.0),
            prefill_cuda_pct=(prefill_cuda_pct if poll_answered else 0.0),
            prefill_mac_pct=(prefill_mac_pct if poll_answered else 0.0),
            accepted=(dspark_avg_accepted if (poll_answered and state == "ACTIVE" and dspark_avg_accepted is not None) else None),
            l0_ms=(l0_ms if (poll_answered and has_step_timers and d_windows > 0) else None),
            rtx_upper_ms=(rtx_up_ms if (poll_answered and has_step_timers and d_windows > 0) else None),
            exposed_wait_ms=(wait_ms if (poll_answered and has_step_timers and d_windows > 0) else None),
            lm_dspark_ms=(lm_dsp_ms if (poll_answered and has_step_timers and d_windows > 0) else None),
            hidden_ms=(hidden_ms if (poll_answered and has_step_timers and d_windows > 0) else None),
            wire_gbps=(wire_gbps if poll_answered else 0.0),
            rpc_rtt_ms=(rpc_rtt_ms if (poll_answered and has_rpc) else None),
            active_slots=int(active_slots or 0),
            waiting_slots=int(waiting_slots or 0),
            answered=poll_answered,
            worker_ok=(not worker_down),
        )
        self._tape.append(tape_sample)
        if tape_sample.has_datum:
            self._last_datum_mono = now_mono
        last_datum_age_s = max(0.0, now_mono - self._last_datum_mono) if self._last_datum_mono is not None else None

        # Residency rows (GPU0..1 + Mac R0..R1)
        residency: list[ResidencyRow] = []
        if isinstance(gpu_totals, list) and isinstance(gpu_useds, list):
            for idx in range(min(len(gpu_totals), len(gpu_useds))):
                tot_b = _as_float_opt(gpu_totals[idx])
                if tot_b is None or tot_b <= 0.0:
                    continue
                used_b = _as_float_opt(gpu_useds[idx]) or 0.0
                residency.append(ResidencyRow(
                    label=f"GPU{idx}",
                    kind="cuda",
                    used_gib=used_b / GIB,
                    cap_gib=tot_b / GIB,
                    status="breach" if used_b > tot_b else "ok",
                ))
        if workers:
            for idx, (wid, wh) in enumerate(workers.items()):
                rlabel = f"Mac {wid.upper()}" if wid.lower().startswith("r") else f"Mac {wid}"
                rkind = "metal_r1" if idx >= 1 else "metal"
                if isinstance(wh, dict) and wh:
                    used_g = _num(wh, "metal_active_bytes", 0.0) / GIB
                    lim_b = _num(wh, "metal_limit_bytes", 0.0)
                    cap_g = (lim_b / GIB) if lim_b > 0.0 else None
                    breach = cap_g is not None and used_g > cap_g
                    residency.append(ResidencyRow(
                        label=rlabel,
                        kind=rkind,
                        used_gib=used_g,
                        cap_gib=cap_g,
                        status="breach" if breach else "ok",
                    ))
                else:
                    residency.append(ResidencyRow(
                        label=rlabel,
                        kind=rkind,
                        status="unmonitored",
                        note="unmonitored",
                    ))
        else:
            # No --worker passed: R0 is handshake snapshot from /afd_stats (never claim live!)
            if isinstance(stats, dict) and _num(stats, "mac_metal_limit_bytes") > 0:
                used_g = _num(stats, "mac_metal_active_bytes") / GIB
                cap_g = _num(stats, "mac_metal_limit_bytes") / GIB
                residency.append(ResidencyRow(
                    label="Mac R0",
                    kind="metal",
                    used_gib=used_g,
                    cap_gib=cap_g,
                    status="snapshot",
                    note="handshake snapshot",
                ))
            else:
                residency.append(
                    ResidencyRow(
                        label="Mac R0",
                        kind="metal",
                        status="unmonitored",
                        note="handshake snapshot" if stats is not None else "unmonitored",
                    )
                )
            if ep_world >= 2:
                residency.append(ResidencyRow(label="Mac R1", kind="metal_r1", status="unmonitored", note="unmonitored"))

        # Honest Guards (never assert healthy facts when stats/workers are unreachable!)
        if isinstance(stats, dict):
            fp8_on = bool(stats.get("fp8_wire_enabled"))
            fp8_calls = int(_num(stats, "fp8_wire_calls", 0.0))
            wire_breach = fp8_on or fp8_calls > 0
            wire_text = (
                f"fp8 active · fp8 calls {fp8_calls}"
                if wire_breach
                else f"bf16 lossless · fp8 calls {fp8_calls}"
            )
            wire_guard = GuardItem("wire", wire_text, breach=wire_breach)
        else:
            wire_guard = GuardItem("wire", "unmonitored", breach=False, dim=True)

        has_worker_health = any(bool(wh) for wh in workers.values())
        if isinstance(stats, dict) or has_worker_health:
            overflows = int(_num(stats, "mac_reserve_overflows", 0.0)) if isinstance(stats, dict) else 0
            growth = int(_num(stats, "mac_max_mid_pass_growth", 0.0)) if isinstance(stats, dict) else 0
            for wh in workers.values():
                if isinstance(wh, dict) and wh:
                    overflows = max(overflows, int(_num(wh, "reserve_overflows", 0.0)))
                    growth = max(growth, int(_num(wh, "max_mid_pass_growth", 0.0)))
            res_breach = overflows > 0 or growth > 0
            reserve_guard = GuardItem(
                "reserve",
                f"overflows {overflows} · growth {_fmt_bytes_short(growth)}",
                breach=res_breach,
            )
        else:
            reserve_guard = GuardItem("reserve", "unmonitored", breach=False, dim=True)

        # Throttle local macOS vm_stat swap & local-worker probes to >= 1 Hz (zero overhead at 2 Hz / 4 Hz poll)
        if once_mode or self._last_swap_mono is None or (now_mono - self._last_swap_mono) >= 1.0:
            self._cached_swap_mb = self._swap_probe_fn()
            if self.local_swap_mode == "auto" and self._explicit_rig_mac is None:
                if self._custom_local_worker_probe:
                    self._cached_local_worker = bool(self._local_worker_probe_fn())
                    self._cached_local_worker_pids = set()
                else:
                    self._cached_local_worker_pids = local_mac_worker_pids()
                    self._cached_local_worker = bool(self._cached_local_worker_pids)
            self._last_swap_mono = now_mono
        local_swap = self._cached_swap_mb
        if self.local_swap_mode == "off":
            is_rig_mac = False
        elif self.local_swap_mode == "on":
            is_rig_mac = True
        elif self._explicit_rig_mac is not None:
            is_rig_mac = bool(self._explicit_rig_mac)
        else:
            is_rig_mac = bool(has_local_worker_socket) or bool(self._cached_local_worker)
        if local_swap is None:
            swap_guard = GuardItem("swap", "unmonitored · not on a Mac", breach=False, dim=True)
        elif is_rig_mac:
            swap_guard = GuardItem("local Mac swap", f"{local_swap:.2f} MB", breach=(local_swap > 0.01))
        else:
            swap_guard = GuardItem("this Mac swap", f"{local_swap:.2f} MB", breach=False, dim=True)

        rss_gib = (_num(stats, "host_rss_bytes") / GIB) if isinstance(stats, dict) and _num(stats, "host_rss_bytes") > 0 else None
        if rss_gib is not None:
            engram_b = _num(stats, "engram_bytes") if isinstance(stats, dict) else 0.0
            if engram_b > 0:
                eng_note = "engram nvme" if rss_gib < 32.0 else "engram ram"
                host_text = f"RSS {rss_gib:.1f} GiB · {eng_note}"
            else:
                host_text = f"RSS {rss_gib:.1f} GiB"
        else:
            host_text = "RSS —"

        guards = [
            wire_guard,
            reserve_guard,
            swap_guard,
            GuardItem("host", host_text, breach=False, dim=(rss_gib is None)),
        ]

        # Source checkmarks
        hz_lbl = f"{int(round(self.poll_hz))}Hz" if abs(self.poll_hz - round(self.poll_hz)) < 0.05 else f"{self.poll_hz:.1f}Hz"
        stats_detail = hz_lbl if stats_ok else ""
        if not stats_ok and stats_err:
            raw_err = _CTRL_RX.sub("", str(stats_err)).strip()
            if raw_err.startswith("HTTP "):
                stats_detail = _sanitize_text(raw_err, 16)
            elif raw_err == "invalid json":
                stats_detail = "invalid json"
            elif raw_err == "response too large":
                stats_detail = "resp too large"
        sources = [
            SourceStatus("stats", stats_ok, stats_detail),
            SourceStatus("api", api_ok),
        ]
        for wid, wh in workers.items():
            sources.append(SourceStatus(wid, bool(wh)))

        # Positive standalone detection ONLY (explicit --standalone flag OR stats active with remote_layers == 0).
        # Never infer standalone from missing/404 stats sidecar so split rigs never hide Mac guards.
        exec_topo = "split"
        if self.standalone or (stats_ok and isinstance(stats, dict) and stats.get("active") is True and _int_opt(stats, "remote_layers") == 0):
            raw_topo = str(stats.get("execution_topology") or "").strip() if isinstance(stats, dict) else ""
            if raw_topo in ("standalone_gpu", "standalone_mac"):
                exec_topo = raw_topo
            else:
                exec_topo = "standalone_mac" if sys.platform == "darwin" else "standalone_gpu"

        cuda_dev_lbl = "Apple Silicon Metal 4 (Standalone)" if exec_topo == "standalone_mac" else (
            "CUDA GPU (Standalone)" if exec_topo == "standalone_gpu" else (
                f"{tp_size}× CUDA (TP={tp_size})" if tp_size > 1 else "CUDA GPU"
            )
        )
        metal_dev_lbl = "" if exec_topo != "split" else (f"{ep_world}× Mac (EP={ep_world})" if ep_world > 1 else "Mac Metal")

        idle_secs = (now_mono - self._last_active_mono) if (state == "IDLE" and self._last_active_mono is not None) else None
        frame = MonitorFrame(
            mode="live",
            gate5=live_gate5(self._samples, base, interval=self.poll_interval_s, concurrency=active_slots,
                             expected=(self.model_slug, self.model_meta.get("upstream_repo")) if self.model_slug else (),
                             swap=local_swap if is_rig_mac else None),
            execution_topology=exec_topo,
            model=model_name,
            local_layers=local_layers,
            total_layers=total_layers,
            tp_size=tp_size,
            ep_world=ep_world,
            drafter=drafter_label,
            state=state,
            idle_seconds=idle_secs,
            active_slots=active_slots,
            max_slots=max_slots,
            waiting_slots=waiting_slots,
            tok_s=tok_s,
            prefill_tok_s=prefill_tok_s,
            prefill_busy_pct=prefill_busy_pct,
            prefill_cuda_pct=prefill_cuda_pct,
            prefill_mac_pct=prefill_mac_pct,
            sparkline=list(self._tok_history),
            prefill_history=list(self._prefill_history),
            dspark_acc_history=list(self._acc_history),
            tape_samples=[dataclasses.asdict(s) for s in self._tape],
            last_datum_age_s=last_datum_age_s,
            stalled=poll_stalled,
            stall_detail=stall_detail,
            dspark_avg_accepted=dspark_avg_accepted,
            dspark_target_k=dspark_target_k,
            dspark_calls=dspark_calls,
            link_cap_gbps=link_cap_gbps,
            ep_transport_label=ep_transport_label,
            poll_hz=self.poll_hz,
            activity_badge=activity_badge,
            cuda_device_label=cuda_dev_lbl,
            metal_device_label=metal_dev_lbl,
            window_label=window_label,
            window_s=self.window_s,
            step_ms=step_ms,
            hidden_ms=hidden_ms,
            hidden_pct=hidden_pct,
            speedup_x=speedup_x,
            windows_per_s=windows_per_s,
            has_step_timers=has_step_timers and (step_ms is not None),
            avg_rows=avg_rows,
            avg_rpcs=avg_rpcs,
            l0_to_k_ms=l0_ms,
            rtx_upper_ms=rtx_up_ms,
            coord_shared_expert_ms=coord_shared_expert_ms,
            exposed_wait_ms=wait_ms,
            lm_dspark_ms=lm_dsp_ms,
            serial_ms=serial_ms,
            actual_ms=actual_ms,
            mac_wall_ms=mac_wall_ms,
            has_rpc=has_rpc,
            rpc_rtt_ms=rpc_rtt_ms,
            rpc_recv_blocked_ms=rpc_recv_blocked_ms,
            rpc_gpu_ms=rpc_gpu_ms,
            rpc_worker_ms=rpc_worker_ms,
            rpc_wire_ms=rpc_wire_ms,
            wire_tx_gbps=wire_tx_gbps,
            wire_rx_gbps=wire_rx_gbps,
            schedule_family=schedule_family,
            telemetry_version=telemetry_version,
            mac_avg_queue_wait_us=mac_avg_queue_wait_us,
            mac_avg_inflight_rpcs=mac_avg_inflight_rpcs,
            mac_rdma_rtt_us=mac_rdma_rtt_us,
            residency=residency,
            guards=guards,
            sources=sources,
            api_url=self.api_url,
            stats_url=self.stats_url,
            tuning_loaded=tuning_loaded,
        )

        # Hold the last decode step (drawn dimmed, flagged `step_stale`) while IDLE or while a tick
        # carries no decode windows (pure prefill), so the figure stays informative but never claims to be live.
        if state == "ACTIVE" and frame.has_step_timers:
            self._last_active_frame = frame
        elif state in ("IDLE", "ACTIVE") and not frame.has_step_timers and self._last_active_frame is not None:
            prev = self._last_active_frame
            frame.step_stale = True
            frame.has_step_timers = prev.has_step_timers
            frame.step_ms = prev.step_ms
            frame.hidden_ms = prev.hidden_ms
            frame.hidden_pct = prev.hidden_pct
            frame.speedup_x = prev.speedup_x
            frame.avg_rows = prev.avg_rows
            frame.avg_rpcs = prev.avg_rpcs
            frame.l0_to_k_ms = prev.l0_to_k_ms
            frame.rtx_upper_ms = prev.rtx_upper_ms
            frame.coord_shared_expert_ms = prev.coord_shared_expert_ms
            frame.exposed_wait_ms = prev.exposed_wait_ms
            frame.lm_dspark_ms = prev.lm_dspark_ms
            frame.serial_ms = prev.serial_ms
            frame.actual_ms = prev.actual_ms
            frame.mac_wall_ms = prev.mac_wall_ms
            frame.has_rpc = prev.has_rpc
            frame.rpc_rtt_ms = prev.rpc_rtt_ms
            frame.rpc_recv_blocked_ms = prev.rpc_recv_blocked_ms
            frame.rpc_gpu_ms = prev.rpc_gpu_ms
            frame.rpc_worker_ms = prev.rpc_worker_ms
            frame.rpc_wire_ms = prev.rpc_wire_ms
        return frame


# =============================================================================
# Receipt Replay Adapter (`--replay <receipt.json>`)
# =============================================================================
def _build_replay_staircase(receipt: dict[str, Any], slots: int = 30) -> tuple[list[float], list[tuple[str, float, float]]]:
    """Build weighted 5-phase `C=1 -> C=2 -> C=4 -> C=8 -> C=16` staircase from receipt metrics."""
    metrics = receipt.get("metrics") or {}
    c1 = metrics.get("c1") or {}
    phases: list[tuple[str, float, float]] = []  # (label, tok_s, wall_s)
    c1_tps = _num(c1, "pooled_tok_s", 0.0)
    prompts = c1.get("prompts") or {}
    c1_wall = sum(_num(p, "wall_s", 0.0) for p in prompts.values() if isinstance(p, dict))
    if c1_tps > 0:
        phases.append(("C=1", c1_tps, c1_wall if c1_wall > 0 else 5.0))
    for row in metrics.get("concurrency") or []:
        if not isinstance(row, dict):
            continue
        c = int(row.get("concurrency") or 0)
        tps = _num(row, "agg_tok_s", 0.0)
        wall = _num(row, "wall_s", 2.0)
        if c > 0 and tps > 0:
            phases.append((f"C={c}", tps, wall if wall > 0 else 2.0))
    if not phases:
        return [0.0] * slots, []
    tot_wall = sum(w for _, _, w in phases)
    counts = [max(2, round((w / tot_wall) * slots)) for _, _, w in phases]
    while sum(counts) > slots:
        mx = max(range(len(counts)), key=lambda i: counts[i])
        if counts[mx] <= 1:
            break
        counts[mx] -= 1
    while sum(counts) < slots:
        counts[-1] += 1
    vals: list[float] = []
    for (_, tps, _), cnt in zip(phases, counts):
        vals.extend([tps] * cnt)
    return vals[:slots], phases


def _receipt_phases(metrics: dict, telemetry: dict) -> dict:
    """Prefer the current per-window deltas while accepting legacy receipt telemetry."""
    phases = metrics.get("concurrency_stats")
    if phases is None:
        phases = telemetry.get("concurrency_stats")
    if phases is None:
        return {}
    if not isinstance(phases, dict) or not all(
        isinstance(key, str) and re.fullmatch(r"c[1-9][0-9]{0,4}", key) and isinstance(value, dict)
        for key, value in phases.items()
    ):
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", "Invalid receipt concurrency statistics")
    return phases


def frame_from_receipt(receipt_path: str | Path, *, phase: str | None = None) -> MonitorFrame:
    """Build a canonical `MonitorFrame` from a committed `hybridafd.benchmark.v1` receipt."""
    p = Path(receipt_path)
    if not p.is_file():
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Receipt file not found: {p}")
    try:
        rec = _read_replay(p)
    except Exception as exc:
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Invalid receipt JSON ({p}): {exc}") from exc
    if isinstance(rec, dict) and isinstance(rec.get("timers"), dict) and "receipt_id" in rec and "phase" in rec:
        data = gate5_from_bundle(rec)
        if phase is not None and phase.lower() != rec["phase"]:
            data = DagOccupancyData(model=data.model, origin=data.origin, issue="missing concurrency point").explain()
        return MonitorFrame(mode="replay", model=_sanitize_text(data.model) or "—", state="ACTIVE",
                            activity_badge="DECODE", active_slots=data.concurrency, gate5=data)
    if not isinstance(rec, dict) or not isinstance(rec.get("metrics"), dict):
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Receipt missing 'metrics' object: {p}")
    try:
        return _receipt_frame(rec, phase)
    except (AttributeError, ValueError, TypeError, OverflowError, IndexError, KeyError) as exc:
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", "Invalid monitor receipt fields.") from exc


def _receipt_frame(rec, phase):

    topo = rec.get("topology") or {}
    model_obj = topo.get("model") or {}
    placement = topo.get("placement") or {}
    nodes = topo.get("nodes") or []
    metrics = rec.get("metrics") or {}
    mem = metrics.get("memory") or {}
    telem = metrics.get("telemetry") if isinstance(metrics.get("telemetry"), dict) else {}
    parity = metrics.get("parity") or {}

    model_name = str(model_obj.get("name") or model_obj.get("id") or "deepseek-v41-flash")
    slug_guess = re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")
    if "deepseek" in slug_guess and "v4" in slug_guess:
        slug_guess = "deepseek-v41-flash"
    total_layers = _int_opt(model_obj, "layers")
    local_layers = _int_opt(placement, "local_layers")

    cuda_nodes = [n for n in nodes if isinstance(n, dict) and n.get("kind") == "cuda"]
    metal_nodes = [n for n in nodes if isinstance(n, dict) and n.get("kind") == "metal"]
    tp_size = sum(int(n.get("gpus") or 1) for n in cuda_nodes) or 1
    ep_world = max(1, len(metal_nodes))

    drafter_obj = model_obj.get("drafter") or {}
    drafter_name = _sanitize_text(str(drafter_obj.get("name") or "").replace("Adaptive ", "").strip(), max_len=32) or None

    # Pick requested or peak concurrency telemetry phase
    conc_stats = _receipt_phases(metrics, telem)
    conc_rows = [r for r in (metrics.get("concurrency") or []) if isinstance(r, dict)]
    selected_c = 1
    selected_tps = _num(metrics.get("c1") or {}, "pooled_tok_s", 0.0)
    selected_wall = 0.0
    st: dict[str, Any] = {}
    st_is_run_avg = False
    if phase and phase.lower() == "c1":
        st = conc_stats.get("c1") or (telem["c1_stats"] if isinstance(telem.get("c1_stats"), dict) else {})
        selected_c = 1
        prompts = (metrics.get("c1") or {}).get("prompts") or {}
        selected_wall = sum(_num(pr, "wall_s", 0.0) for pr in prompts.values() if isinstance(pr, dict))
    elif phase and phase.lower() in conc_stats:
        st = conc_stats[phase.lower()]
        c_num = int(re.sub(r"\D", "", phase) or "1")
        selected_c = c_num
        for r in conc_rows:
            if int(r.get("concurrency") or 0) == c_num:
                selected_tps = _num(r, "agg_tok_s", selected_tps)
                selected_wall = _num(r, "wall_s", 0.0)
                break
    elif conc_stats:
        best_key = max(conc_stats.keys(), key=lambda k: int(re.sub(r"\D", "", k) or "0"))
        st = conc_stats[best_key]
        selected_c = int(re.sub(r"\D", "", best_key) or "1")
        for r in conc_rows:
            if int(r.get("concurrency") or 0) == selected_c:
                selected_tps = _num(r, "agg_tok_s", selected_tps)
                selected_wall = _num(r, "wall_s", 0.0)
                break
    elif isinstance(telem.get("c1_stats"), dict):
        st = telem["c1_stats"]
        selected_c = 1
        prompts = (metrics.get("c1") or {}).get("prompts") or {}
        selected_wall = sum(_num(pr, "wall_s", 0.0) for pr in prompts.values() if isinstance(pr, dict))
    elif isinstance(metrics.get("afd_stats"), dict) and _num(metrics["afd_stats"], "window_calls", 0.0) > 0:
        st_is_run_avg = True
        ast = metrics["afd_stats"]
        wc = _num(ast, "window_calls", 1.0)
        st = {
            "l0_to_k_ms": _num(ast, "us_l0_to_k", 0.0) / (wc * 1000.0),
            "rtx_upper_only_ms": _num(ast, "us_rtx_upper_only", 0.0) / (wc * 1000.0),
            "upper_total_ms": _num(ast, "us_upper_total", 0.0) / (wc * 1000.0),
            "lm_head_ms": _num(ast, "us_lm_head", 0.0) / (wc * 1000.0),
            "dspark_ms": _num(ast, "us_dspark", 0.0) / (wc * 1000.0),
            "overlap_saved_ms": _num(ast, "us_overlap_saved", 0.0) / (wc * 1000.0),
            "mac_wall_sum_ms": _num(ast, "us_mac_wall", 0.0) / (wc * 1000.0),
            "mac_gpu_sum_ms": _num(ast, "us_mac_gpu", 0.0) / (wc * 1000.0),
            "wire_rtt_sum_ms": _num(ast, "us_wire_rtt", 0.0) / (wc * 1000.0),
            "overlap_hidden_ratio": _num(ast, "overlap_hidden_ratio", 0.0),
            "windows": wc,
            "pingpong_calls": _num(ast, "pingpong_calls", 0.0),
            "avg_rows_per_window": _num(ast, "window_rows", wc) / wc,
            "wire_tx_kib_per_window": _num(ast, "wire_bytes_tx", 0.0) / (wc * 1024.0),
            "wire_rx_kib_per_window": _num(ast, "wire_bytes_rx", 0.0) / (wc * 1024.0),
            "dspark_avg_accepted": ast.get("dspark_avg_accepted"),
            "dspark_last_target_k": ast.get("dspark_last_target_k"),
            "dspark_block": ast.get("dspark_block"),
        }
        if conc_rows:
            best_row = max(conc_rows, key=lambda r: int(r.get("concurrency") or 0))
            selected_c = int(best_row.get("concurrency") or 1)
            selected_tps = _num(best_row, "agg_tok_s", selected_tps)
            selected_wall = _num(best_row, "wall_s", 0.0)

    max_slots = max([selected_c] + [int(r.get("concurrency") or 0) for r in conc_rows]) or 1
    spark_vals, spark_phases = _build_replay_staircase(rec, slots=30)

    if isinstance(st, dict) and "l0_to_k_ms" not in st and "us_l0_to_k" in st and "us_upper_total" in st and _num(st, "window_calls", 0.0) > 0:
        wc = _num(st, "window_calls", 1.0)
        ast_fb = metrics.get("afd_stats") if isinstance(metrics.get("afd_stats"), dict) else {}
        st = {
            **st,
            "l0_to_k_ms": _num(st, "us_l0_to_k", 0.0) / (wc * 1000.0),
            "rtx_upper_only_ms": _num(st, "us_rtx_upper_only", 0.0) / (wc * 1000.0),
            "upper_total_ms": _num(st, "us_upper_total", 0.0) / (wc * 1000.0),
            "lm_head_ms": _num(st, "us_lm_head", 0.0) / (wc * 1000.0),
            "dspark_ms": _num(st, "us_dspark", 0.0) / (wc * 1000.0),
            "overlap_saved_ms": _num(st, "us_overlap_saved", 0.0) / (wc * 1000.0),
            "mac_wall_sum_ms": _num(st, "us_mac_wall", 0.0) / (wc * 1000.0),
            "mac_gpu_sum_ms": _num(st, "us_mac_gpu", 0.0) / (wc * 1000.0),
            "wire_rtt_sum_ms": _num(st, "us_wire_rtt", 0.0) / (wc * 1000.0),
            "windows": wc,
            "avg_rows_per_window": _num(st, "window_rows", wc) / wc,
            "wire_tx_kib_per_window": _num(st, "wire_bytes_tx", 0.0) / (wc * 1024.0),
            "wire_rx_kib_per_window": _num(st, "wire_bytes_rx", 0.0) / (wc * 1024.0),
            "dspark_avg_accepted": st.get("dspark_avg_accepted") if st.get("dspark_avg_accepted") is not None else ast_fb.get("dspark_avg_accepted"),
            "dspark_block": st.get("dspark_block") if st.get("dspark_block") is not None else ast_fb.get("dspark_block"),
        }

    has_step_timers = isinstance(st, dict) and ("l0_to_k_ms" in st and "upper_total_ms" in st)
    l0_ms = _num(st, "l0_to_k_ms")
    rtx_up_ms = _num(st, "rtx_upper_only_ms")
    upper_tot_ms = _num(st, "upper_total_ms")
    wait_ms = max(0.0, upper_tot_ms - rtx_up_ms)
    lm_dsp_ms = _num(st, "lm_head_ms") + _num(st, "dspark_ms")
    actual_ms = l0_ms + rtx_up_ms + wait_ms + lm_dsp_ms
    hidden_ms = _num(st, "overlap_saved_ms")
    mac_wall_ms = _num(st, "mac_wall_sum_ms")
    mac_gpu_sum = _num(st, "mac_gpu_sum_ms")
    wire_rtt_sum = _num(st, "wire_rtt_sum_ms")
    serial_ms = actual_ms + hidden_ms
    hidden_pct = (
        _num(st, "overlap_hidden_ratio") * 100.0
        if "overlap_hidden_ratio" in st
        else ((hidden_ms / mac_wall_ms * 100.0) if mac_wall_ms > 0 else 0.0)
    )
    speedup_x = (serial_ms / actual_ms) if actual_ms > 0 else None

    windows = _num(st, "windows", 0.0)
    pp_calls = _num(st, "pingpong_calls", 0.0)
    remote_layers: int | None = (
        (total_layers - local_layers)
        if (total_layers is not None and local_layers is not None and total_layers > local_layers)
        else None
    )
    avg_rows = _num(st, "avg_rows_per_window", 0.0) if "avg_rows_per_window" in st else None
    avg_rpcs: float | None = None
    if remote_layers is not None and remote_layers > 0:
        avg_rpcs = (
            ((pp_calls * 2.0 + max(0.0, windows - pp_calls)) * float(remote_layers)) / windows
            if windows > 0
            else float(remote_layers)
        )
    has_rpc = wire_rtt_sum > 0 and avg_rpcs is not None and avg_rpcs > 0
    rpc_rtt_ms = (wire_rtt_sum / avg_rpcs) if (has_rpc and avg_rpcs) else 0.0
    rpc_gpu_ms = min(rpc_rtt_ms, (mac_gpu_sum / avg_rpcs)) if (has_rpc and avg_rpcs) else 0.0
    rpc_worker_ms = max(0.0, min(rpc_rtt_ms - rpc_gpu_ms, (mac_wall_ms - mac_gpu_sum) / avg_rpcs)) if (has_rpc and avg_rpcs) else 0.0
    rpc_wire_ms = max(0.0, rpc_rtt_ms - rpc_gpu_ms - rpc_worker_ms) if has_rpc else 0.0
    if st_is_run_avg:
        # Whole-run /afd_stats snapshot: derive per-window wire throughput directly from
        # bytes_per_window / actual_step_ms instead of dividing whole-run windows by a single phase's wall_s.
        windows_per_s = (1000.0 / actual_ms) if actual_ms > 0 else None
        wire_tx_gbps = (
            (_num(st, "wire_tx_kib_per_window") * 1024.0 * 8.0) / (actual_ms * 1e6)
            if (actual_ms > 0 and _num(st, "wire_tx_kib_per_window") > 0)
            else None
        )
        wire_rx_gbps = (
            (_num(st, "wire_rx_kib_per_window") * 1024.0 * 8.0) / (actual_ms * 1e6)
            if (actual_ms > 0 and _num(st, "wire_rx_kib_per_window") > 0)
            else None
        )
    else:
        windows_per_s = (windows / selected_wall) if (windows > 0 and selected_wall > 0) else None
        wire_tx_gbps = (
            (_num(st, "wire_tx_kib_per_window") * 1024.0 * windows * 8.0) / (selected_wall * 1e9)
            if (windows > 0 and selected_wall > 0 and _num(st, "wire_tx_kib_per_window") > 0)
            else None
        )
        wire_rx_gbps = (
            (_num(st, "wire_rx_kib_per_window") * 1024.0 * windows * 8.0) / (selected_wall * 1e9)
            if (windows > 0 and selected_wall > 0 and _num(st, "wire_rx_kib_per_window") > 0)
            else None
        )

    # Residency rows
    residency: list[ResidencyRow] = []
    mem_nodes = mem.get("nodes") or []
    mac_idx = 0
    for mn in mem_nodes:
        if not isinstance(mn, dict):
            continue
        kind = str(mn.get("kind") or "")
        if kind == "cuda":
            per_gpu = mn.get("per_gpu_peak_gib")
            lim_tot = _num(mn, "limit_gib", _num(mn, "total_gib", 0.0))
            if isinstance(per_gpu, list) and len(per_gpu) >= 1:
                per_cap = lim_tot / float(len(per_gpu)) if lim_tot > 0 else None
                for gi, gused in enumerate(per_gpu):
                    ug = float(gused)
                    residency.append(ResidencyRow(
                        label=f"GPU{gi}",
                        kind="cuda",
                        used_gib=ug,
                        cap_gib=per_cap,
                        status="breach" if (per_cap is not None and ug > per_cap) else "ok",
                    ))
            else:
                ug = _num(mn, "peak_gib", _num(mn, "used_gib"))
                residency.append(ResidencyRow(
                    label="GPU0",
                    kind="cuda",
                    used_gib=ug,
                    cap_gib=lim_tot if lim_tot > 0 else None,
                    status="breach" if (lim_tot > 0 and ug > lim_tot) else "ok",
                ))
        elif kind == "metal":
            ug = _num(mn, "peak_gib", _num(mn, "used_gib"))
            cap = _num(mn, "limit_gib", _num(mn, "total_gib", 0.0))
            residency.append(ResidencyRow(
                label=f"Mac R{mac_idx}",
                kind="metal_r1" if mac_idx >= 1 else "metal",
                used_gib=ug,
                cap_gib=cap if cap > 0 else None,
                status="breach" if (cap > 0 and ug > cap) else "ok",
            ))
            mac_idx += 1

    overflows = int(_num(mem, "reserve_overflows", 0.0))
    growth = int(_num(mem, "max_mid_pass_growth_bytes", 0.0))
    rss_gib = _num(mem, "host_rss_peak_gib", _num(mem, "host_rss_gib", 0.0))
    engram_desc = str((model_obj.get("features") or {}).get("engram_storage") or "").lower()
    engram_tag = "engram nvme" if "nvme" in engram_desc else ("engram ram" if engram_desc else "")
    host_str = f"RSS {rss_gib:.1f} GiB" + (f" · {engram_tag}" if engram_tag else "") if rss_gib > 0 else "RSS —"
    swap_delta_raw = mem.get("swap_delta_mb")
    if swap_delta_raw is None:
        swap_delta_raw = mem.get("swap_growth_mb")
    if isinstance(swap_delta_raw, (int, float)) and not isinstance(swap_delta_raw, bool) and math.isfinite(float(swap_delta_raw)):
        swap_delta = float(swap_delta_raw)
        swap_guard = GuardItem("swap", f"{swap_delta:.1f} MB Δswap", breach=(swap_delta > 0.05))
    else:
        swap_guard = GuardItem("swap", "unmonitored · not on a Mac", breach=False, dim=True)
    guards = [
        GuardItem("wire", "bf16 lossless · fp8 calls 0", breach=False),
        GuardItem("reserve", f"overflows {overflows} · growth {_fmt_bytes_short(growth)}", breach=(overflows > 0 or growth > 0)),
        swap_guard,
        GuardItem("host", host_str, breach=False),
    ]

    sources = [SourceStatus("stats", True, "2Hz"), SourceStatus("api", True)]
    for i in range(ep_world):
        sources.append(SourceStatus(f"r{i}", True))

    # DSpark acceptance + per-phase staircase acceptance history (100% honest from receipt telemetry)
    dspark_target_k = _int_opt(drafter_obj, "block") or _int_opt(st, "dspark_last_target_k")
    dspark_avg_acc: float | None = None
    if isinstance(st, dict) and "dspark_avg_accepted" in st:
        raw_acc = st.get("dspark_avg_accepted")
        if isinstance(raw_acc, (int, float)) and not isinstance(raw_acc, bool) and math.isfinite(float(raw_acc)):
            dspark_avg_acc = max(0.0, float(raw_acc))
    dspark_calls_val: int | None = int(windows) if (_num(st, "dspark_ms", 0.0) > 0 or (dspark_avg_acc or 0.0) > 0) else 0

    phase_acc_map: dict[str, float] = {}
    if isinstance(telem.get("c1_stats"), dict) and "dspark_avg_accepted" in telem["c1_stats"]:
        phase_acc_map["C=1"] = _num(telem["c1_stats"], "dspark_avg_accepted", 0.0)
    for ck, cv in conc_stats.items():
        if isinstance(cv, dict) and "dspark_avg_accepted" in cv:
            cnum = int(re.sub(r"\D", "", ck) or "0")
            if cnum > 0:
                phase_acc_map[f"C={cnum}"] = _num(cv, "dspark_avg_accepted", 0.0)
    acc_history: list[float] = []
    if spark_phases and spark_vals:
        # Match phase slot counts to spark_vals
        for v in spark_vals:
            matched_acc = dspark_avg_acc or 0.0
            for plbl, ptps, _ in spark_phases:
                if abs(v - ptps) < 1e-3 and plbl in phase_acc_map:
                    matched_acc = phase_acc_map[plbl]
                    break
            acc_history.append(matched_acc)
    else:
        acc_history = [dspark_avg_acc or 0.0] * len(spark_vals)

    # Link capacity and honest EP transport label from topology.links (never fabricate TB5/RDMA or 10GbE!)
    link_cap_gbps: float | None = None
    host_link_label = ""
    ep_transport_label = ""
    tcp_links = 0
    tcp_link_gbps: list[float] = []
    for lnk in (topo.get("links") or []):
        if not isinstance(lnk, dict):
            continue
        tr = str(lnk.get("transport") or "").lower()
        lg = _num(lnk, "link_gbps", 0.0)
        if "tb5_rdma" in tr:
            ep_transport_label = "TB5 RDMA"
        elif "tb5_tcp" in tr:
            ep_transport_label = "TB5 TCP"
        elif "tb5_pcie" in tr:
            tcp_links += 1
            eff_g = _num(lnk, "effective_gbps", 0.0) or (lg if lg > 0 else 25.0)
            tcp_link_gbps.append(eff_g)
            link_cap_gbps = eff_g
            host_link_label = "25G+ TB5 NIC"
        elif "100gbe" in tr:
            tcp_links += 1
            eff_g = lg if lg > 0 else 100.0
            tcp_link_gbps.append(eff_g)
            link_cap_gbps = eff_g
        elif "25gbe" in tr:
            tcp_links += 1
            eff_g = lg if lg > 0 else 25.0
            tcp_link_gbps.append(eff_g)
            link_cap_gbps = eff_g
        elif _LINK_2P5_RX.search(tr):
            link_cap_gbps = lg if lg > 0 else 2.5
        elif "tcp_10gbe" in tr or "10gbe" in tr:
            tcp_links += 1
            eff_g = lg if lg > 0 else 10.0
            tcp_link_gbps.append(eff_g)
            link_cap_gbps = eff_g
        elif "usb4" in tr or "40g" in tr:
            if lg > 0:
                link_cap_gbps = lg
            elif link_cap_gbps is None:
                link_cap_gbps = 40.0
        elif lg > 0 and link_cap_gbps is None:
            link_cap_gbps = lg
    if not ep_transport_label and ep_world > 1 and tcp_links >= 2:
        per_link = tcp_link_gbps[0] if tcp_link_gbps else (link_cap_gbps or 10.0)
        ep_transport_label = f"Dual {per_link:g}GbE"
        link_cap_gbps = max(link_cap_gbps or 0.0, per_link * 2.0)

    # Compact hardware titles for CUDA and Metal cards
    cuda_dev_lbl = f"{tp_size}× CUDA" if tp_size > 1 else "CUDA GPU"
    if cuda_nodes:
        raw_cd = _sanitize_text(cuda_nodes[0].get("label") or cuda_nodes[0].get("device") or "", max_len=96)
        raw_cd = re.sub(r"\s*\([^)]*(\)|$)", " ", raw_cd).replace("Max-Q", "").replace("Blackwell", "").replace("Workstation Edition", "").replace("NVIDIA ", "")
        raw_cd = re.sub(r"\s*TP=\d+", "", raw_cd)
        raw_cd = re.sub(r"\s+", " ", raw_cd).strip()
        if raw_cd:
            cuda_dev_lbl = _sanitize_text(raw_cd, max_len=22)
    metal_dev_lbl = f"{ep_world}× Mac" if ep_world > 1 else "Mac Metal"
    if metal_nodes:
        raw_md = _sanitize_text(metal_nodes[0].get("device") or metal_nodes[0].get("label") or "", max_len=96)
        raw_md = re.sub(r"\s*\([^)]*(\)|$)", " ", raw_md).replace("Apple ", "")
        raw_md = re.sub(r"\s+", " ", raw_md).strip()
        if raw_md:
            metal_dev_lbl = _sanitize_text(f"{ep_world}× {raw_md}" if ep_world > 1 else raw_md, max_len=22)

    matched = _sanitize_text(parity.get("matched") or "", max_len=24)
    parity_status = _sanitize_text(parity.get("status") or "", max_len=16).lower()
    parity_str = f"{matched} exact parity" if (matched and parity_status == "exact") else (f"parity {parity_status}" if parity_status else "")
    rig_short = _sanitize_text((rec.get("rig") or {}).get("short_name") or "", max_len=64)
    c1_tps = _num(metrics.get("c1") or {}, "pooled_tok_s", 0.0)
    cap_parts = [x for x in (parity_str, "run-avg step" if st_is_run_avg else "", rig_short) if x]
    if c1_tps > 0 and selected_c > 1 and selected_tps > 0:
        cap_parts.append(f"C=1 {c1_tps:.1f} → C={selected_c} {selected_tps:.1f} tok/s")
    caption = " · ".join(cap_parts)

    return MonitorFrame(
        mode="replay",
        gate5=gate5_from_receipt(rec, phase.lower() if phase else f"c{selected_c}"),
        model=slug_guess,
        local_layers=local_layers,
        total_layers=total_layers,
        tp_size=tp_size,
        ep_world=ep_world,
        drafter=drafter_name,
        state="ACTIVE",
        active_slots=selected_c,
        max_slots=max_slots,
        waiting_slots=0,
        tok_s=selected_tps,
        prefill_tok_s=0.0,
        prefill_busy_pct=0.0,
        sparkline=spark_vals,
        prefill_history=[0.0] * len(spark_vals),
        dspark_acc_history=acc_history,
        spark_phases=spark_phases,
        dspark_avg_accepted=dspark_avg_acc,
        dspark_target_k=dspark_target_k,
        dspark_calls=dspark_calls_val,
        link_cap_gbps=link_cap_gbps,
        host_link_label=host_link_label,
        ep_transport_label=ep_transport_label,
        poll_hz=2.0,
        activity_badge="DECODE",
        cuda_device_label=cuda_dev_lbl,
        metal_device_label=metal_dev_lbl,
        window_label="replay",
        window_s=3,
        step_ms=actual_ms if has_step_timers else None,
        hidden_ms=hidden_ms if has_step_timers else None,
        hidden_pct=hidden_pct if has_step_timers else None,
        speedup_x=speedup_x if has_step_timers else None,
        windows_per_s=windows_per_s,
        has_step_timers=has_step_timers,
        avg_rows=avg_rows,
        avg_rpcs=avg_rpcs if has_step_timers else None,
        l0_to_k_ms=l0_ms,
        rtx_upper_ms=rtx_up_ms,
        exposed_wait_ms=wait_ms,
        lm_dspark_ms=lm_dsp_ms,
        serial_ms=serial_ms,
        actual_ms=actual_ms,
        mac_wall_ms=mac_wall_ms,
        has_rpc=has_rpc,
        rpc_rtt_ms=rpc_rtt_ms,
        rpc_gpu_ms=rpc_gpu_ms,
        rpc_worker_ms=rpc_worker_ms,
        rpc_wire_ms=rpc_wire_ms,
        wire_tx_gbps=wire_tx_gbps,
        wire_rx_gbps=wire_rx_gbps,
        residency=residency,
        guards=guards,
        sources=sources,
        caption=caption,
    )


def replay_frames_from_receipt(receipt_path: str | Path) -> list[tuple[MonitorFrame, float]]:
    """Build an interactive sequence of `(MonitorFrame, hold_s)` using ONLY real measured phases from a receipt.

    Starts on the peak frame (`frame_from_receipt`, held 3.0 s), then cycles through real measured
    `IDLE`, `PREFILL` (from `metrics.context` when present), and every real concurrency phase (`C=1..C=max`).
    """
    p = Path(receipt_path)
    peak = frame_from_receipt(p)
    try:
        rec = _read_replay(p)
    except Exception:
        return [(peak, 3.0)]
    metrics = rec.get("metrics") if isinstance(rec, dict) else None
    if not isinstance(metrics, dict):
        return [(peak, 3.0)]

    seq: list[tuple[MonitorFrame, float]] = [(peak, 3.0)]
    telem = metrics.get("telemetry") if isinstance(metrics.get("telemetry"), dict) else {}
    conc_stats = _receipt_phases(metrics, telem)
    conc_rows = [r for r in (metrics.get("concurrency") or []) if isinstance(r, dict)]

    # Build real measured phase list in ascending concurrency order
    ordered_phases: list[tuple[int, str]] = []
    if _num(metrics.get("c1") or {}, "pooled_tok_s", 0.0) > 0:
        ordered_phases.append((1, "c1"))
    seen_c = {1} if ordered_phases else set()
    for row in conc_rows:
        c = _int_opt(row, "concurrency")
        if c and c > 0 and c not in seen_c and (_num(row, "agg_tok_s", 0.0) > 0 or f"c{c}" in conc_stats):
            seen_c.add(c)
            ordered_phases.append((c, f"c{c}"))
    ordered_phases.sort(key=lambda item: item[0])

    # Only build a multi-phase cycle if there are >= 2 distinct phases or a measured prefill tier
    ctx = metrics.get("context") if isinstance(metrics.get("context"), dict) else {}
    best_pf_key = ""
    best_pf_tps = 0.0
    for ck, cv in ctx.items():
        if not isinstance(cv, dict):
            continue
        pf = _num(cv, "cold_prefill_tok_s", 0.0)
        if pf > best_pf_tps:
            best_pf_tps = pf
            best_pf_key = str(ck)

    if len(ordered_phases) < 2 and best_pf_tps <= 0:
        return seq

    # 1. IDLE transition frame (real resident weights, quiet dimmed last step; no synthetic duration)
    idle_f = dataclasses.replace(
        peak,
        state="IDLE",
        idle_seconds=None,
        active_slots=0,
        waiting_slots=0,
        tok_s=0.0,
        prefill_tok_s=0.0,
        prefill_busy_pct=0.0,
        activity_badge="",
        window_label="replay · idle",
        step_stale=True,
        wire_tx_gbps=None,
        wire_rx_gbps=None,
        has_rpc=False,
    )
    seq.append((idle_f, 1.8))

    # 2. Real PREFILL frame (measured cold_prefill_tok_s only; never synthesize busy %, slots, wire, or DSpark)
    if best_pf_tps > 0:
        pre_base = frame_from_receipt(p, phase="c1") if ordered_phases and ordered_phases[0][0] == 1 else peak
        pre_f = dataclasses.replace(
            pre_base,
            state="ACTIVE",
            activity_badge="PREFILL",
            active_slots=None,
            waiting_slots=None,
            tok_s=0.0,
            prefill_tok_s=best_pf_tps,
            prefill_busy_pct=0.0,
            dspark_avg_accepted=None,
            wire_tx_gbps=None,
            wire_rx_gbps=None,
            has_rpc=False,
            window_label=f"replay · prefill {best_pf_key}" if best_pf_key else "replay · prefill",
            step_stale=True,
        )
        seq.append((pre_f, 2.2))

    # 3. Real ascending concurrency phases up to peak (peak itself is already index 0, so stop before peak C)
    peak_c = peak.active_slots or 1
    full_spark = list(peak.sparkline)
    full_phases = list(peak.spark_phases)
    phase_frames_built = 0
    for idx, (c_val, phase_key) in enumerate(ordered_phases):
        if c_val == peak_c and len(ordered_phases) > 1:
            continue
        pf = frame_from_receipt(p, phase=phase_key)
        # Progressive trace climbing through the real measured phases up to this point
        if full_spark and len(ordered_phases) > 1:
            frac = max(1, int(round(len(full_spark) * float(idx + 1) / float(len(ordered_phases)))))
            prog_spark = full_spark[:frac]
            prog_phases = full_phases[: idx + 1] if full_phases else []
        else:
            prog_spark = list(pf.sparkline)
            prog_phases = list(pf.spark_phases)
        pf = dataclasses.replace(
            pf,
            window_label=f"replay · C={c_val}",
            sparkline=prog_spark,
            spark_phases=prog_phases,
        )
        seq.append((pf, 2.0))
        phase_frames_built += 1

    # Give the peak frame a matching label only if we actually cycle through multiple phases
    if phase_frames_built > 0 or best_pf_tps > 0:
        seq[0] = (dataclasses.replace(peak, window_label=f"replay · C={peak_c}"), 3.0)
    return seq


# =============================================================================
# Horizon Renderer (shared `_Canvas` / `_BIG_DIGITS` from `cli/horizon_tui.py`)
# =============================================================================
# Grammar: hue = machine (green CUDA above the wire, violet Metal below it, cyan wire),
# shade = rank (bright rank 0, deep rank 1), glyph weight = work type (thick = full layer,
# thin = attention only). Every number is drawn once, next to the thing it measures.
def _find_guard(frame: MonitorFrame, label: str) -> GuardItem | None:
    for g in frame.guards:
        if g.label == label:
            return g
    return None


def _link_label(frame: MonitorFrame) -> str:
    """Host link label from measured capacity (never fabricates 10GbE when capacity is unknown or offline)."""
    if frame.state == "OFFLINE":
        return ""
    if (frame.host_link_label or "").strip():
        return frame.host_link_label.strip()
    ep = (frame.ep_transport_label or "").strip()
    if ep.lower().startswith("dual"):
        return ep
    if frame.link_cap_gbps is not None and frame.link_cap_gbps > 0:
        cap = float(frame.link_cap_gbps)
        if cap <= 25.0 or cap in (50.0, 100.0, 200.0, 400.0):
            return f"{cap:g}GbE"
        return f"{cap:g}G"
    return "link"


def _ep_label(frame: MonitorFrame) -> str:
    """Mac-to-Mac shard link, only when EP > 1 and only the transport the topology actually reported."""
    if (frame.ep_world or 1) <= 1:
        return ""
    ep = (frame.ep_transport_label or "").strip()
    return f"EP={frame.ep_world}" + (f" {ep}" if ep and not ep.lower().startswith("dual") else "")


def _badge_parts(frame: MonitorFrame) -> list[_Part]:
    if frame.state == "PAUSED":
        return [("● PAUSED", "WARN", True)]
    if frame.state == "OFFLINE":
        return [("! OFFLINE", "FAULT", True)]
    if frame.state == "IDLE":
        idle_s = f" {int(frame.idle_seconds)}s" if frame.idle_seconds is not None else ""
        return [(f"○ IDLE{idle_s}", "INK3")]
    act = (frame.activity_badge or "DECODE").upper()
    if act in ("PREFILL", "MIXED"):
        return [(f"● {act}", "CYAN", True)]
    return [("● DECODE", "INK1", True)]


def _mem_parts(row: ResidencyRow | None, compact: bool, used_w: int, cap_w: int) -> list[_Part]:
    if row is None:
        return [("—", "INK4")]
    if row.used_gib is None or not row.cap_gib or row.cap_gib <= 0:
        if row.used_gib is not None:
            return [(f"{row.used_gib:.1f} G", "INK1")]
        return [(row.note or "unmonitored", "INK3")]
    breach = row.status == "breach"
    pct = (row.used_gib / row.cap_gib) * 100.0
    num_tok = "FAULT" if breach else "INK1"
    rest_tok = "FAULT" if breach else "INK3"
    if compact:
        parts: list[_Part] = [(f"{row.used_gib:.1f}", num_tok, breach), (f"/{row.cap_gib:.1f}G ", rest_tok), (f"{pct:.0f}%", rest_tok)]
    else:
        parts = [(f"{row.used_gib:{used_w}.1f}", num_tok, breach), (f" / {row.cap_gib:{cap_w}.1f} G  ", rest_tok), (f"{pct:3.0f}%", rest_tok)]
    if breach:
        parts.append((" !", "FAULT", True))
    elif row.status == "snapshot":
        parts.append(("  snapshot", "INK4"))
    return parts


def _guard_items(frame: MonitorFrame, include_wire: bool) -> list[tuple[list[_Part], bool]]:
    """Compact guard items as `(parts, breach)`; healthy guards stay quiet, breaches turn FAULT."""
    items: list[tuple[list[_Part], bool]] = []
    g_wire = _find_guard(frame, "wire")
    if include_wire and g_wire is not None:
        if g_wire.breach:
            items.append(([("! wire fp8 active", "FAULT", True)], True))
        elif g_wire.dim:
            items.append(([("wire ", "INK3"), ("unmonitored", "INK4")], False))
        else:
            items.append(([("wire ", "INK3"), ("bf16 · 0 fp8", "INK2")], False))
    g_swap = (
        _find_guard(frame, "local Mac swap")
        or _find_guard(frame, "this Mac swap")
        or _find_guard(frame, "local swap")
        or _find_guard(frame, "swap")
    )
    if g_swap is not None:
        head = g_swap.text.split(" · ")[0]
        lbl = g_swap.label
        if g_swap.breach:
            items.append(([(f"! {lbl} {head}", "FAULT", True)], True))
        elif g_swap.dim:
            if head.startswith("unmonitored"):
                items.append(([("swap ", "INK3"), ("unmonitored", "INK4")], False))
            else:
                items.append(([(f"{lbl} ", "INK3"), (head, "INK4")], False))
        else:
            items.append(([(f"{lbl} ", "INK3"), (head, "INK2")], False))
    g_rsv = _find_guard(frame, "reserve")
    if g_rsv is not None:
        m = re.match(r"overflows (\d+) · growth (.+)$", g_rsv.text)
        if g_rsv.breach:
            txt = f"{m.group(1)} overflows · growth {m.group(2)}" if m else g_rsv.text
            items.append(([(f"! reserve {txt}", "FAULT", True)], True))
        elif g_rsv.dim or not m:
            items.append(([("reserve ", "INK3"), (g_rsv.text if not g_rsv.dim else "unmonitored", "INK4" if g_rsv.dim else "INK2")], False))
        else:
            items.append(([("reserve ", "INK3"), (f"{m.group(1)} overflows", "INK2")], False))
    g_host = _find_guard(frame, "host")
    if g_host is not None:
        items.append(([("host ", "INK3"), (g_host.text, "INK4" if g_host.dim else "INK2")], False))
    items.sort(key=lambda it: 0 if it[1] else 1)
    return items


def _layout_horizon(
    frame: MonitorFrame,
    *,
    width: int,
    height: int | None = None,
    mono: bool = False,
    ply_mode: str = "solid",
    show_help: bool = False,
) -> _Canvas:
    """Lay the Horizon monitor out on a cell canvas (shared by the ANSI TUI and the SVG hero)."""
    cw = max(72, min(int(width), _MAX_CONTENT_WIDTH))
    cv = _Canvas(cw)
    X = _GUTTER
    idle = frame.state == "IDLE"
    offline = frame.state == "OFFLINE"
    stale = bool(frame.step_stale) or idle
    narrow = cw < 92

    # ---- Header: brand, model, rig | state badge, slots, queue (queue count never drops) --------
    r_hdr = cv.row("hdr")
    badge = _badge_parts(frame)
    slot_opts: list[list[_Part]] = []
    if frame.active_slots is not None and frame.max_slots is not None:
        slots_txt = f"  {frame.active_slots}/{frame.max_slots}"
        if frame.waiting_slots is not None:
            w_tok, w_bold = ("WARN", True) if frame.waiting_slots > 0 else ("INK3", False)
            slot_opts.append([(slots_txt, "INK2"), (f" · {frame.waiting_slots} waiting", w_tok, w_bold)])
            slot_opts.append([(slots_txt, "INK2"), (f"+{frame.waiting_slots}", w_tok, w_bold)])
        else:
            slot_opts.append([(slots_txt, "INK2")])
    else:
        slot_opts.append([])
    rig = " + ".join(x for x in (frame.cuda_device_label, frame.metal_device_label) if x)
    left_opts: list[list[_Part]] = []
    if rig:
        left_opts.append([(frame.model, "INK2"), (f" · {rig}", "INK3")])
    left_opts.append([(frame.model, "INK2")])
    brand_end = 1 + len("HybridAFD") + 2
    chosen: tuple[list[_Part], list[_Part]] | None = None
    for s_opt in slot_opts:
        for l_opt in left_opts:
            if brand_end + _plen(l_opt) + 2 + _plen(badge) + _plen(s_opt) <= cw - 1:
                chosen = (l_opt, s_opt)
                break
        if chosen:
            break
    if chosen is None:
        s_opt = slot_opts[-1]
        room = max(1, cw - 1 - brand_end - 2 - _plen(badge) - _plen(s_opt))
        model_txt = frame.model if len(frame.model) <= room else frame.model[: max(1, room - 1)] + "…"
        chosen = ([(model_txt, "INK2")], s_opt)
    cv.put(r_hdr, 1, "HybridAFD", "INK1", bold=True)
    cv.seq(r_hdr, brand_end, chosen[0])
    cv.right(r_hdr, badge + chosen[1])

    # ---- Hero (pinned right across ALL 4 views) + left-side 1-row trace (rows 2..5) -------------
    cv.row("gapA")
    prefill_hero = (
        frame.state == "ACTIVE"
        and (frame.activity_badge or "").upper() == "PREFILL"
        and (frame.prefill_tok_s or 0.0) > 0.0
    )
    if prefill_hero:
        hero_txt = f"{min(99999.0, float(frame.prefill_tok_s or 0.0)):.0f}"
        hero_tok = "CYAN"
        unit_p: _Part = ("prefill tok/s", "CYAN", True)
        if frame.prefill_busy_pct > 0.0:
            cap_opts: list[list[_Part]] = [
                [(f"{max(0.0, min(100.0, frame.prefill_busy_pct)):.0f}%", "INK2"), (" busy ", "INK3"), unit_p],
                [unit_p],
            ]
        else:
            cap_opts = [[unit_p]]
    else:
        tv = frame.tok_s
        hero_txt = "-.-" if tv is None else (f"{tv:.1f}" if tv < 999.95 else f"{min(99999.0, tv):.0f}")
        quiet = idle or offline or tv is None
        hero_tok = "INK4" if quiet else "INK1"
        unit_p = ("tok/s", "INK3" if quiet else "INK1", not quiet)
        if offline:
            cap_opts = [[("offline · ", "INK3"), unit_p]]
        elif frame.state == "PAUSED":
            cap_opts = [[("paused · ", "WARN"), unit_p]]
        elif idle:
            idle_lbl = f"idle {int(frame.idle_seconds)}s · " if frame.idle_seconds is not None else "idle · "
            cap_opts = [[(idle_lbl, "INK3"), unit_p]]
        else:
            wl = (frame.window_label or "").strip()
            avg_p: list[_Part] = [(f"{wl} ", "INK3")] if wl else []
            cap_opts = [avg_p + [unit_p], [unit_p]]
            if frame.tok_s is not None and frame.active_slots and frame.active_slots > 0:
                cap_opts.insert(0, [(f"{frame.tok_s / frame.active_slots:.1f}", "INK2"), ("/req · ", "INK3")] + avg_p + [unit_p])
                cap_opts.insert(1, [(f"{frame.tok_s / frame.active_slots:.1f}", "INK2"), ("/req · ", "INK3"), unit_p])
    big = _big_rows(hero_txt)
    hero_x = max(2, cw - 1 - len(big[0]))
    hero_rows = [cv.row("hero"), cv.row("hero"), cv.row("hero")]
    for i in range(3):
        cv.put(hero_rows[i], hero_x, big[i], hero_tok, bold=True)
    # Row 5 (`heroCap` / former `gapB`): right-aligned hero caption under big digits; left stays quiet
    r_hcap = cv.row("heroCap")
    chosen_cap = next((c for c in cap_opts if _plen(c) <= max(23, cw - 1 - X)), cap_opts[-1])
    cv.right(r_hcap, chosen_cap)

    if frame.state == "ACTIVE" and not prefill_hero and frame.prefill_busy_pct >= 2.0:
        pre: list[_Part] = [("prefill ", "CYAN"), (f"{min(100.0, frame.prefill_busy_pct):.0f}%", "INK1", True), (" busy", "CYAN")]
        if (frame.prefill_tok_s or 0.0) > 0.0:
            pre += [(" · ", "INK4"), (f"{float(frame.prefill_tok_s or 0.0) / 1000.0:.1f}k", "INK1", True), (" tok/s", "CYAN")]
        if X + _plen(pre) + 2 <= hero_x:
            cv.seq(hero_rows[0], X, pre)
    if frame.sparkline:
        if frame.mode == "replay" and frame.spark_phases:
            p0, p1 = frame.spark_phases[0][0], frame.spark_phases[-1][0]
            if p0 == p1:
                trace_lbl = p0
            elif len(f"{p0}→{p1}") > 7 and p0.startswith("C=") and p1.startswith("C="):
                trace_lbl = f"{p0}→{p1[2:]}"
            else:
                trace_lbl = f"{p0}→{p1}"
        else:
            trace_lbl = ""
        avail = min(TAPE_COLS, max(0, hero_x - 2 - X))
        if avail >= 8:
            vals = [max(0.0, float(v)) for v in frame.sparkline]
            if len(vals) > avail:
                vals = [vals[int(i * len(vals) / avail)] for i in range(avail)] if frame.mode == "replay" else vals[-avail:]
            if not trace_lbl:
                trace_lbl = f"{max(1, int(round(len(vals) / max(0.01, frame.poll_hz))))}s"
            peak = max(vals)
            cv.put(hero_rows[2], 2, trace_lbl[:7], "INK3")
            lid = cv.register_lane((hero_rows[2],), kind="decode", x0=X, n=len(vals))
            for i, v in enumerate(vals):
                ch = "▁" if (peak <= 0 or v <= 0) else SPARK_BLOCKS[max(0, min(7, int(round(v / peak * 7))))]
                newest = i == len(vals) - 1 and not idle and v > 0
                cv.put(hero_rows[2], X + i, ch, "INK2" if newest else "INK4", lane=lid)

    # ---- Placement: one row per rank, 1 column = 1 layer, the wire is the horizon ----------------
    cuda_res = [r for r in frame.residency if r.kind == "cuda"][:4]
    metal_res = [r for r in frame.residency if r.kind != "cuda"][:4]
    gpu_rows: list[tuple[str, ResidencyRow | None]] = [(r.label, r) for r in cuda_res]
    if not gpu_rows:
        gpu_rows = [(f"GPU{i}", None) for i in range(max(1, min(2, frame.tp_size or 1)))]
    elif len(gpu_rows) == 1 and (frame.tp_size or 1) > 1:
        gpu_rows = [(f"GPU×{frame.tp_size}", gpu_rows[0][1])]
    mac_rows: list[tuple[str, ResidencyRow | None]] = [(r.label.replace("Mac R", "Mac").replace(" ", ""), r) for r in metal_res]
    if not mac_rows:
        mac_rows = [(f"Mac{i}", None) for i in range(max(1, min(2, frame.ep_world or 1)))]
    n_g, n_m = len(gpu_rows), len(mac_rows)
    solid = ply_mode != "rows" and n_g <= 2 and n_m <= 2

    def _ply(rank: int, n: int) -> tuple[str, str, str, str]:
        """(thick, thin, left-half, right-half) glyphs for one rank's row."""
        if not solid:
            return ("▆", "▂", "▌", "▐")
        if n >= 2 and rank >= 1:
            return ("▀", "▔", "▘", "▝")
        return ("▄", "▁", "▖", "▗")

    all_rows = [r for _, r in gpu_rows + mac_rows]
    nums = [r for r in all_rows if r is not None and r.used_gib is not None and r.cap_gib]
    used_w = max([len(f"{r.used_gib:.1f}") for r in nums] or [4])
    cap_w = max([len(f"{r.cap_gib:.1f}") for r in nums] or [4])
    mem_c = max(_plen(_mem_parts(r, True, used_w, cap_w)) for r in all_rows)
    mem_f = max(_plen(_mem_parts(r, False, used_w, cap_w)) for r in all_rows)

    K, L = frame.local_layers, frame.total_layers
    have_band = K is not None and L is not None and L > 0 and 0 <= K <= L
    blk = int(frame.dspark_target_k) if (frame.drafter and frame.dspark_target_k and 1 <= frame.dspark_target_k <= 16) else 0
    per, slots = 1, False
    if have_band:
        assert K is not None and L is not None
        pick: tuple[int, bool] | None = None
        for want_slots in ((True, False) if blk else (False,)):
            for cand in (1, 2, 3, 4, 5, 6, 8, 10, 12):
                if X + math.ceil(L / cand) + 3 + ((1 + blk) if want_slots else 0) + 2 + mem_c <= cw - 1:
                    pick = (cand, want_slots)
                    break
            if pick:
                break
        if pick is None:
            have_band = False
        else:
            per, slots = pick
    lc = kf = kh = rem = 0
    if have_band:
        assert K is not None and L is not None
        lc = math.ceil(L / per)
        k2 = max(0, min(2 * lc, int(round(K / per * 2))))
        if K > 0 and k2 == 0:
            k2 = 1
        if K < L and k2 >= 2 * lc:
            k2 = 2 * lc - 1
        kf, kh = divmod(k2, 2)
        rem = lc - kf - kh
    bw = (lc + 3 + ((1 + blk) if slots else 0)) if have_band else 0
    mem_col = (X + bw + 2) if have_band else X
    mem_full = mem_col + mem_f <= cw - 1

    r_axis = cv.row("axis")
    if have_band:
        assert K is not None and L is not None
        k_lbl = f"K={K}"
        k_col = X if K == 0 else min(X + kf, X + lc - len(k_lbl))
        k_end = cv.put(r_axis, k_col, k_lbl, "INK1", bold=True)
        if K > 0 and cv.place(r_axis, X, [("L0", "INK3")]):
            cv.place(r_axis, X + 3, [("full", "INK4")])
        last_lbl = f"L{L - 1}"
        if K < L:
            cv.place(r_axis, X + lc - len(last_lbl), [(last_lbl, "INK3")])
            if not cv.place(r_axis, k_end + 1, [("attention", "INK4")]):
                cv.place(r_axis, k_end + 1, [("attn", "INK4")])
        cv.place(r_axis, X + lc + 1, [("LM", "INK3")])
        if frame.drafter:
            acc = frame.dspark_avg_accepted
            show_acc = (
                acc is not None
                and frame.dspark_target_k
                and not idle
                and (frame.dspark_calls is None or frame.dspark_calls > 0 or acc > 0)
            )
            base = re.sub(r"[-\s]\d+$", "", frame.drafter) or frame.drafter
            d_parts: list[_Part] = (
                [(base, "INK3"), (f" {acc:.1f}/{frame.dspark_target_k}", "INK1", True)] if show_acc else [(frame.drafter, "INK3")]
            )
            if not cv.place(r_axis, X + lc + 4, d_parts):
                cv.place(r_axis, X + lc + 4, [(frame.drafter, "INK3")])
        if per > 1:
            note = [(f"1 column = {per} layers", "INK4")]
            if cv.free(r_axis, cw - 1 - _plen(note), _plen(note)):
                cv.right(r_axis, note)
    else:
        cv.put(r_axis, X, "layer split unknown" + (" · pass --model" if frame.mode == "live" and not offline else ""), "INK4")

    def _host_row(label: str, row: ResidencyRow | None, rank: int, n: int, metal: bool) -> None:
        r = cv.row("host")
        fill = ("METAL_0" if rank == 0 else "METAL_1") if metal else ("CUDA_0" if rank == 0 else "CUDA_1")
        ink = ("METAL_0" if rank == 0 else "METAL_1_INK") if metal else ("CUDA_0" if rank == 0 else "CUDA_1_INK")
        cv.put(r, 2, label[:7], ink, bold=True)
        thick, thin, half_l, half_r = _ply(rank, n)
        unmon = offline or (row is not None and row.status == "unmonitored")
        if have_band:
            if metal:
                if rem + kh > 0:
                    if unmon:
                        cv.put(r, X + kf, "┄" * (rem + kh), "INK4")
                    else:
                        m_thick = half_l if (mono and solid) else thick
                        c = cv.put(r, X + kf, half_r * kh, fill)
                        cv.put(r, c, m_thick * rem, fill)
            elif unmon:
                cv.put(r, X, "┄" * (lc + 3), "INK4")
            else:
                c = cv.put(r, X, thick * kf, fill)
                c = cv.put(r, c, half_l * kh, fill)
                c = cv.put(r, c, thin * rem, fill)
                c = cv.put(r, c + 1, thick * 2, fill)
                if slots:
                    acc = frame.dspark_avg_accepted
                    n2 = 0
                    if acc is not None and not idle:
                        n2 = max(0, min(2 * blk, int(round(acc * 2))))
                    full_n, half_n = divmod(n2, 2)
                    c = cv.put(r, c + 1, thick * full_n, fill)
                    c = cv.put(r, c, half_l * half_n, fill)
                    empty = blk - full_n - half_n
                    # Empty draft slots: neutral track in color, thin rule when color is unavailable
                    cv.put(r, c, (thin if mono else thick) * empty, "INK3" if mono else "TRACK")
        cv.seq(r, mem_col, _mem_parts(row, not mem_full, used_w, cap_w))

    for i, (lbl, row) in enumerate(gpu_rows):
        _host_row(lbl, row, min(i, 1), n_g, False)

    r_wire = cv.row("wire")
    cv.put(r_wire, 2, "wire", "CYAN", bold=True)
    wire_g = max(frame.wire_tx_gbps or 0.0, frame.wire_rx_gbps or 0.0)
    link_lbl = _link_label(frame)
    if offline:
        g_link: list[_Part] = [("offline", "INK4")]
    elif idle:
        g_link = [(link_lbl, "CYAN"), (" idle", "INK3")] if link_lbl else [("idle", "INK3")]
    else:
        g_link = [(link_lbl, "CYAN")] if link_lbl else []
        if frame.wire_tx_gbps is not None or frame.wire_rx_gbps is not None:
            g_link.append(((f" {wire_g:.2f} Gb/s" if g_link else f"{wire_g:.2f} Gb/s"), "INK1"))
    g_link_rtt = list(g_link)
    if frame.has_rpc and frame.rpc_rtt_ms > 0:
        g_link_rtt += [(" · RTT ", "CYAN"), (f"{frame.rpc_rtt_ms:.2f} ms", "INK2" if stale else "INK1")]
    ep_txt = _ep_label(frame)
    g_ep: list[_Part] = [(ep_txt, "CYAN")] if ep_txt else []
    g_wire = _find_guard(frame, "wire")
    g_guard: list[_Part] = []
    if g_wire is not None:
        if g_wire.breach:
            g_guard = [("! fp8 active", "FAULT", True)]
        elif not g_wire.dim:
            g_guard = [("bf16 · 0 fp8", "INK3")]
    wire_breach = bool(g_wire is not None and g_wire.breach)
    wire_opts = [
        [g_link_rtt, g_ep, g_guard],
        [g_link_rtt, g_guard] if wire_breach else [g_link_rtt, g_ep],
        [g_link, g_guard] if wire_breach else [g_link_rtt],
        [g_link],
    ]
    wire_groups: list[list[_Part]] = [g_link]
    for opt in wire_opts:
        groups = [g for g in opt if g]
        if X + 3 + sum(_plen(g) for g in groups) + 4 * (len(groups) - 1) + 3 <= cw - 1:
            wire_groups = groups
            break
    guard_on_wire = bool(g_guard) and any(g is g_guard for g in wire_groups)
    c = cv.put(r_wire, X, "──", "CYAN_FILL") + 1
    for gi, grp in enumerate(wire_groups):
        if gi:
            c = cv.put(r_wire, c + 1, "──", "CYAN_FILL") + 1
        c = cv.seq(r_wire, c, grp)
    cv.put(r_wire, c + 1, "─" * max(0, cw - 1 - (c + 1)), "CYAN_FILL")

    for i, (lbl, row) in enumerate(mac_rows):
        _host_row(lbl, row, min(i, 1), n_m, True)

    # ---- One decode step, to scale: serial pair (hypothetical, dim) over actual pair --------------
    cv.row("gapC")
    timers = bool(frame.has_step_timers and frame.serial_ms > 0 and frame.actual_ms > 0)
    if timers:
        bar_w = max(30, min(80, cw - X - 12))
        vx = X + bar_w + 2
        hid_ms = max(0.0, frame.hidden_ms or 0.0)
        l0 = max(0.0, frame.l0_to_k_ms)
        up = max(0.0, frame.rtx_upper_ms)
        wt = max(0.0, frame.exposed_wait_ms)
        lm = max(0.0, frame.lm_dspark_ms)
        scale = l0 + up + wt + lm + hid_ms
        a, b, m, lmc = _alloc_bar_widths([l0, up, wt + hid_ms, lm], bar_w, scale)
        hid_c = min(m, int(round(hid_ms / scale * bar_w))) if (hid_ms > 0 and scale > 0) else 0
        if hid_ms > 0 and hid_c == 0 and m >= 2:
            hid_c = 1
        if wt > 0 and hid_c == m and m >= 2:
            hid_c = m - 1
        wait_c = m - hid_c
        show_serial = hid_c > 0 and (height is None or len(cv.rows) + 9 <= height)
        if solid:
            s_thick, s_thin, s_metal = "▄", "▂", ("▘" if mono else "▀")
        else:
            s_thick, s_thin, s_metal = "▆", "▂", "▆"
        known = K is not None and L is not None and 0 <= K <= L

        r_lbl = cv.row("steplbl")
        cv.put(r_lbl, 2, "last" if stale else "step", "INK3")
        seg_local = [f"L0–{K - 1} full", f"L0–{K - 1}", "full"] if (known and K) else ["local full", "local"]
        seg_attn = [f"L{K}–{(L or 1) - 1} attention", "attention", "attn"] if (known and K is not None and L is not None and K < L) else ["attention", "attn"]
        seg_moe = [f"L{K}–{(L or 1) - 1} MoE + wire", "MoE + wire", "MoE"] if (known and K is not None and L is not None and K < L) else ["MoE + wire", "MoE"]
        seg_lm = ["LM+DS", "LM"] if frame.drafter else ["LM"]
        if show_serial:
            labels = [(0, a, seg_local), (a, b, seg_attn), (a + b, m, seg_moe), (a + b + m, lmc, seg_lm)]
        else:
            labels = [(0, a, seg_local), (a, b, seg_attn), (a + b, wait_c, ["wait"]), (a + b + wait_c, lmc, seg_lm)]
        live_labels = [lab for lab in labels if lab[1] > 0]
        for idx, (pos, _w, variants) in enumerate(live_labels):
            limit = (live_labels[idx + 1][0] - pos - 1) if idx + 1 < len(live_labels) else (cw - 1 - X - pos)
            for txt in variants:
                if len(txt) <= limit and cv.place(r_lbl, X + pos, [(txt, "INK3")]):
                    break

        if show_serial:
            r_s1 = cv.row("serial")
            cv.put(r_s1, 2, "serial", "INK3")
            c = cv.put(r_s1, X, s_thick * a, "CUDA_0", dim=True)
            cv.put(r_s1, c, s_thin * b, "CUDA_0", dim=True)
            cv.put(r_s1, X + a + b + m, s_thick * lmc, "CUDA_0", dim=True)
            cv.right(r_s1, [(f"{frame.serial_ms:.1f} ms", "INK3")], end=vx + 9)
            r_s2 = cv.row("serial")
            cv.put(r_s2, X + a + b, s_metal * m, "METAL_0", dim=True)

        r_a1 = cv.row("actual")
        cv.put(r_a1, 2, "actual", "INK3" if stale else "INK1", bold=not stale)
        c = cv.put(r_a1, X, s_thick * a, "CUDA_0", dim=stale)
        c = cv.put(r_a1, c, s_thin * b, "CUDA_0", dim=stale)
        c = cv.put(r_a1, c + wait_c, s_thick * lmc, "CUDA_0", dim=stale)
        hid_tok, hid_bold = ("INK2", False) if stale else ("INK1", True)
        dim_has_ms = False
        if frame.hidden_ms is not None and hid_c >= 2:
            ms_txt = f"{hid_ms:.1f} ms"
            if hid_c >= len(ms_txt) + len(" hidden") + 4:
                pad = hid_c - len(ms_txt) - len(" hidden") - 4
                cv.seq(r_a1, c, [("├" + "─" * (pad // 2) + " ", "INK3", False, stale), (ms_txt, hid_tok, hid_bold, stale), (" hidden ", "INK3", False, stale), ("─" * (pad - pad // 2) + "┤", "INK3", False, stale)])
                dim_has_ms = True
            elif hid_c >= len(ms_txt) + 4:
                pad = hid_c - len(ms_txt) - 4
                cv.seq(r_a1, c, [("├" + "─" * (pad // 2) + " ", "INK3", False, stale), (ms_txt, hid_tok, hid_bold, stale), (" " + "─" * (pad - pad // 2) + "┤", "INK3", False, stale)])
                dim_has_ms = True
            else:
                cv.put(r_a1, c, "├" + "─" * (hid_c - 2) + "┤", "INK3", dim=stale)
        cv.right(r_a1, [(f"{frame.actual_ms:.1f} ms", hid_tok, hid_bold)], end=vx + 9)

        r_a2 = cv.row("actual")
        m_start = max(X, X + a + b - hid_c)
        m_end = cv.put(r_a2, m_start, s_metal * (X + a + b + wait_c - m_start), "METAL_0", dim=stale)
        if frame.speedup_x is not None and hid_c > 0:
            cv.right(r_a2, [(f"{frame.speedup_x:.2f}×", hid_tok, hid_bold)], end=vx + 9)
        pct_txt = f"{frame.hidden_pct:.0f}%" if frame.hidden_pct is not None else ""
        cap_opts: list[list[_Part]] = []
        if frame.hidden_ms is not None and not dim_has_ms:
            head: list[_Part] = [("hidden ", "INK3"), (f"{hid_ms:.1f} ms", hid_tok, hid_bold)]
            if pct_txt:
                cap_opts.append(head + [(" · ", "INK4"), (pct_txt, "INK2"), (" of Metal", "INK3")])
            cap_opts.append(head)
        elif frame.hidden_ms is not None:
            if frame.mac_wall_ms > 0 and pct_txt:
                cap_opts.append([("Metal ", "INK3"), (f"{frame.mac_wall_ms:.1f} ms", "INK2"), (" · ", "INK4"), (pct_txt, "INK2"), (" hidden", "INK3")])
            if pct_txt:
                cap_opts.append([(pct_txt, "INK2"), (" hidden", "INK3")])
        else:
            cap_opts.append([("overlap unmeasured", "INK4")])
        for cap in cap_opts:
            if cv.place(r_a2, m_end + 2, cap):
                break
        else:
            if frame.hidden_ms is None:
                for txt in ("overlap unmeasured", "unmeasured"):
                    if cv.place(r_a2, vx + 9 - len(txt), [(txt, "INK4")]):
                        break

        r_val = cv.row("vals")
        lm_x = X + a + b + wait_c
        for pos, val, wcols in ((X, l0, a), (X + a, up, b), (lm_x, lm, lmc), (X + a + b, wt, wait_c)):
            if wcols > 0:
                txt = f"{val:.1f}"
                if cv.place(r_val, pos, [(txt, "INK2")]) and pos == lm_x:
                    cv.place(r_val, pos + len(txt) + 1, [("ms", "INK3")])
    elif frame.has_rpc and frame.rpc_rtt_ms > 0:
        r_rtt = cv.row("actual")
        cv.put(r_rtt, 2, "rtt", "INK3")
        rtt_tok, rtt_bold = ("INK2", False) if stale else ("INK1", True)
        full_rtt: list[_Part] = [
            (f"{frame.rpc_rtt_ms:.2f} ms", rtt_tok, rtt_bold),
            ("  =  Metal GPU ", "INK3"),
            (f"{frame.rpc_gpu_ms:.2f}", "INK2"),
            (" + worker ", "INK3"),
            (f"{frame.rpc_worker_ms:.2f}", "INK2"),
            (" + wire ", "INK3"),
            (f"{frame.rpc_wire_ms:.2f}", "INK2"),
        ]
        if not cv.place(r_rtt, X, full_rtt):
            cv.seq(r_rtt, X, full_rtt[:1])
        r_note = cv.row("vals")
        cv.put(r_note, X, "per-RPC round trip · this coordinator reports no step timers", "INK4")
    else:
        r_wait = cv.row("actual")
        cv.put(r_wait, 2, "step", "INK3")
        cv.put(r_wait, X, "no step timers in this receipt" if frame.mode == "replay" else "waiting for decode telemetry…", "INK3")

    # ---- Guards (quiet when healthy) and footer --------------------------------------------------
    cv.row("gapD")
    r_grd = cv.row("guards")
    cv.put(r_grd, 2, "guards", "INK3")
    c = X
    for parts, _breach in _guard_items(frame, include_wire=not guard_on_wire):
        need = _plen(parts) + (3 if c > X else 0)
        if c + need > cw - 1:
            continue
        if c > X:
            c = cv.put(r_grd, c, " · ", "INK4")
        c = cv.seq(r_grd, c, parts)

    r_ftr = cv.row("footer")
    if frame.mode == "replay":
        if show_help:
            left_ftr: list[list[_Part]] = [
                [("Keys: q quit · p pause · v view · n next · r rows · t theme · ? close", "INK1")],
                [("Keys: q quit · p pause · v · n next · r/t · ? close", "INK1")],
                [("Keys: q · p · v · n · r · t · ? close", "INK1")],
            ]
        else:
            left_ftr = [
                [("q quit · p pause · v view · r rows · t theme · ? keys", "INK3")],
                [("q quit · p pause · v · r rows · t theme · ?", "INK3")],
                [("q quit · p pause · r rows · t theme · ? keys", "INK3")],
                [("q quit · p pause · v · r/t · ?", "INK3")],
                [("q quit · p · r/t · ?", "INK3")],
            ]
    else:
        w_opts: list[_Part] = []
        for i, s in enumerate(WINDOW_CHOICES):
            if i:
                w_opts.append(("/", "INK3"))
            w_opts.append((f"{s}s", "INK1", True) if s == frame.window_s else (f"{s}s", "INK3"))
        if show_help:
            left_ftr = [
                [("Keys: q quit · p pause · v view · w ", "INK1")] + w_opts + [(" · r rows · t theme · ? close", "INK1")],
                [("Keys: q quit · p · v · w ", "INK1")] + w_opts + [(" · r/t · ? close", "INK1")],
            ]
        else:
            left_ftr = [
                [("q quit · p pause · v · w ", "INK3")] + w_opts + [(" · r rows · t theme · ? keys", "INK3")],
                [("q quit · p pause · w ", "INK3")] + w_opts + [(" · r rows · t theme · ? keys", "INK3")],
                [("q quit · p pause · v · w ", "INK3")] + w_opts + [(" · r/t · ?", "INK3")],
                [("q quit · p pause · w ", "INK3")] + w_opts + [(" · r/t · ?", "INK3")],
                [("q quit · p · w ", "INK3")] + w_opts + [(" · ?", "INK3")],
            ]

    def _src_parts(detail: bool) -> list[_Part]:
        out: list[_Part] = []
        for i, s in enumerate(frame.sources):
            if i:
                out.append((" · ", "INK4"))
            name = s.name.upper() if re.fullmatch(r"r\d+", s.name) else s.name
            out.append((f"{name} ", "INK3"))
            if s.ok is True:
                out.append(("✓", "INK2"))
            elif s.ok is False:
                out.append(("✗", "FAULT", True))
            else:
                out.append(("—", "INK4"))
            if detail and s.detail:
                out.append((f" {s.detail}", "INK4"))
        return out

    ftr_done = False
    for detail in ((True, False) if not narrow else (False,)):
        right_ftr = _src_parts(detail)
        for lft in left_ftr:
            if 1 + _plen(lft) + 2 + _plen(right_ftr) <= cw - 1:
                cv.seq(r_ftr, 1, lft)
                cv.right(r_ftr, right_ftr)
                ftr_done = True
                break
        if ftr_done:
            break
    if not ftr_done:
        right_ftr = _src_parts(False)
        start = cv.right(r_ftr, right_ftr) if _plen(right_ftr) <= cw - 2 else cw
        if 1 + _plen(left_ftr[-1]) + 2 <= start:
            cv.seq(r_ftr, 1, left_ftr[-1])

    # ---- Short panes: shed spacer rows first, then secondary step rows; never the footer -----------
    if height is not None:
        for tag in ("gapD", "gapA", "gapC", "vals", "steplbl", "axis", "heroCap"):
            if len(cv.rows) <= height:
                break
            cv.drop(tag)
        if len(cv.rows) > height >= 2:
            cv.rows = cv.rows[: height - 1] + [cv.rows[-1]]
            cv.lane_tags = cv.lane_tags[: height - 1] + [cv.lane_tags[-1]]
            cv.tags = cv.tags[: height - 1] + [cv.tags[-1]]
    return cv


def monitor_state_from_frame(
    frame: MonitorFrame,
    *,
    lock: MonitorLockBaseline | None = None,
    tape: Sequence[TapePollSample] | None = None,
) -> HorizonMonitorState:
    """Convert a `MonitorFrame` (+ optional `--lock` baseline / tape) into a `HorizonMonitorState`."""
    poll_s = 1.0 / max(0.2, float(frame.poll_hz or 2.0))
    tape_list: list[TapePollSample] = []
    if tape is not None:
        tape_list = list(tape[-TAPE_COLS:])
    elif frame.tape_samples:
        valid_fields = {f.name for f in dataclasses.fields(TapePollSample)}
        for item in frame.tape_samples[-TAPE_COLS:]:
            if isinstance(item, TapePollSample):
                tape_list.append(item)
            elif isinstance(item, dict):
                tape_list.append(TapePollSample(**{k: v for k, v in item.items() if k in valid_fields}))
    elif frame.sparkline:
        # Synthesize per-poll tape slots from sparkline/prefill/accept histories (e.g. --replay)
        vals = list(frame.sparkline[-TAPE_COLS:])
        pf_hist = list(frame.prefill_history[-len(vals):]) if frame.prefill_history else []
        acc_hist = list(frame.dspark_acc_history[-len(vals):]) if frame.dspark_acc_history else []
        pf_off = len(vals) - len(pf_hist)
        acc_off = len(vals) - len(acc_hist)
        for idx, v in enumerate(vals):
            pf_b = float(pf_hist[idx - pf_off]) if idx >= pf_off else (frame.prefill_busy_pct if idx == len(vals) - 1 else 0.0)
            acc_v = float(acc_hist[idx - acc_off]) if (idx >= acc_off and acc_hist[idx - acc_off] > 0) else frame.dspark_avg_accepted
            tok_v = float(v) if float(v) > 0.0 else None
            tape_list.append(
                TapePollSample(
                    timestamp=idx * poll_s,
                    tok_s=tok_v,
                    prefill_tok_s=frame.prefill_tok_s if pf_b >= 2.0 else None,
                    prefill_busy_pct=pf_b,
                    prefill_cuda_pct=pf_b * 0.6,
                    prefill_mac_pct=pf_b * 0.4,
                    accepted=acc_v if tok_v is not None else None,
                    l0_ms=frame.l0_to_k_ms if (frame.has_step_timers and tok_v is not None) else None,
                    rtx_upper_ms=frame.rtx_upper_ms if (frame.has_step_timers and tok_v is not None) else None,
                    exposed_wait_ms=frame.exposed_wait_ms if (frame.has_step_timers and tok_v is not None) else None,
                    lm_dspark_ms=frame.lm_dspark_ms if (frame.has_step_timers and tok_v is not None) else None,
                    hidden_ms=frame.hidden_ms if (frame.has_step_timers and tok_v is not None) else None,
                    wire_gbps=max(frame.wire_tx_gbps or 0.0, frame.wire_rx_gbps or 0.0),
                    rpc_rtt_ms=frame.rpc_rtt_ms if frame.has_rpc else None,
                    active_slots=int(frame.active_slots or 0),
                    waiting_slots=int(frame.waiting_slots or 0),
                    answered=True,
                    worker_ok=True,
                )
            )

    step_data: StepWaterfallData | None = None
    if frame.has_step_timers and frame.serial_ms > 0 and frame.actual_ms > 0:
        step_data = StepWaterfallData(
            k=frame.local_layers,
            total_layers=frame.total_layers,
            l0_ms=frame.l0_to_k_ms,
            upper_ms=frame.rtx_upper_ms,
            wait_ms=frame.exposed_wait_ms,
            lm_ms=frame.lm_dspark_ms,
            hidden_ms=frame.hidden_ms,
            mac_wall_ms=frame.mac_wall_ms,
            hidden_pct=frame.hidden_pct,
            speedup_x=frame.speedup_x,
            predicted=False,
            drafter=frame.drafter,
            stale=bool(frame.step_stale) or frame.state == "IDLE",
        )

    rig = " + ".join(x for x in (frame.cuda_device_label, frame.metal_device_label) if x)
    return HorizonMonitorState(
        model=frame.model,
        rig_label=rig,
        mode=frame.mode,
        state=frame.state,
        activity_badge=frame.activity_badge or "DECODE",
        idle_seconds=frame.idle_seconds,
        active_slots=frame.active_slots,
        max_slots=frame.max_slots,
        waiting_slots=frame.waiting_slots,
        tok_s=frame.tok_s,
        prefill_tok_s=frame.prefill_tok_s,
        prefill_busy_pct=frame.prefill_busy_pct,
        window_label=frame.window_label,
        window_s=frame.window_s,
        poll_interval_s=poll_s,
        drafter=frame.drafter,
        dspark_avg_accepted=frame.dspark_avg_accepted,
        dspark_target_k=frame.dspark_target_k,
        tape=tape_list,
        lock=lock,
        step=step_data,
        has_rpc=frame.has_rpc,
        rpc_rtt_ms=frame.rpc_rtt_ms,
        rpc_gpu_ms=frame.rpc_gpu_ms,
        rpc_worker_ms=frame.rpc_worker_ms,
        rpc_wire_ms=frame.rpc_wire_ms,
        guards=_guard_items(frame, include_wire=True),
        sources=[(s.name, s.ok, s.detail) for s in frame.sources],
        last_datum_age_s=frame.last_datum_age_s,
        stalled=bool(frame.stalled),
        stall_detail=frame.stall_detail,
    )


def render_monitor_text(
    frame: MonitorFrame,
    *,
    width: int = 96,
    height: int | None = None,
    color_mode: str = "256",
    theme: str = "dark",
    show_help: bool = False,
    ply_mode: str = "solid",
    view: str = "layers",
    tab: str = "tape",
    lock: MonitorLockBaseline | None = None,
) -> str:
    """Render the Horizon monitor (`quiet`, `spectrum`, `delta`, or `layers`; `92+` cols full, `72–91` tight).

    `ply_mode="solid"` fuses each backend's two ranks into one half-block band (needs line-height 1.0);
    `ply_mode="rows"` keeps every rank on its own ¾-height bar for terminals that add line spacing.
    With `color_mode="none"` Metal plies switch to stripes so CUDA and Metal never merge.
    """
    if tab == "gate5":
        return render_frame(frame.gate5_data(), width=width, height=height, color_mode=color_mode,
                            theme=theme, show_help=show_help, view=view)
    w = max(72, int(width))
    v = validate_view(view, default="layers")
    pmode = ply_mode if ply_mode in PLY_MODES else "solid"
    if v in TAPE_VIEWS and _HORIZON_TUI_AVAILABLE:
        h_state = monitor_state_from_frame(frame, lock=lock)
        cv = layout_monitor_tape_canvas(
            h_state,
            view=v,
            width=w,
            height=height if height is not None else HORIZON_HEIGHT,
            mono=(color_mode == "none"),
            ply_mode=pmode,
            show_help=show_help,
        )
    else:
        cv = _layout_horizon(
            frame,
            width=w,
            height=height,
            mono=(color_mode == "none"),
            ply_mode=pmode,
            show_help=show_help,
        )
    return _canvas_to_ansi(cv, color_mode, theme)


# =============================================================================
# Pure-SVG Hero Renderer (shared `canvas_to_svg` + `cli/palette.py`, zero drift)
# =============================================================================
def _receipt_peak_agg_tok_s(rec: dict[str, Any]) -> float:
    """Return peak aggregate decode tok/s across concurrency, opt-in drafter concurrency, and C=1."""
    metrics = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {}
    best = 0.0
    for c_row in metrics.get("concurrency") or ():
        if isinstance(c_row, dict):
            try:
                best = max(best, float(c_row.get("agg_tok_s") or 0.0))
            except (TypeError, ValueError):
                pass
    opt = metrics.get("opt_in_drafter") if isinstance(metrics.get("opt_in_drafter"), dict) else {}
    for c_row in opt.get("concurrency") or ():
        if isinstance(c_row, dict):
            try:
                best = max(best, float(c_row.get("agg_tok_s") or 0.0))
            except (TypeError, ValueError):
                pass
    c1 = metrics.get("c1") if isinstance(metrics.get("c1"), dict) else {}
    try:
        best = max(best, float(c1.get("pooled_tok_s") or 0.0))
    except (TypeError, ValueError):
        pass
    opt_c1 = opt.get("c1") if isinstance(opt.get("c1"), dict) else {}
    for opt_val in (opt_c1.get("pooled_tok_s"), opt.get("c1_pooled_tok_s")):
        try:
            best = max(best, float(opt_val or 0.0))
        except (TypeError, ValueError):
            pass
    return best


def select_peak_hero_receipt(receipts_dir: Path | str) -> tuple[Path | None, float]:
    """Select the multi-machine HybridAFD receipt with the highest peak aggregate decode tok/s."""
    rdir = Path(receipts_dir)
    if not rdir.is_dir():
        return None, 0.0
    best_path: Path | None = None
    best_tok_s = -1.0
    for p in sorted(rdir.glob("*.json")):
        if p.name.startswith("standalone_"):
            continue
        try:
            rec = _read_replay(p)
        except Exception:
            continue
        if not isinstance(rec, dict) or rec.get("schema") != BENCHMARK_SCHEMA:
            continue
        rig = rec.get("rig") if isinstance(rec.get("rig"), dict) else {}
        nodes = (rec.get("topology") or {}).get("nodes") if isinstance(rec.get("topology"), dict) else None
        node_count = int(rig.get("node_count") or (len(nodes) if isinstance(nodes, list) else 0) or 0)
        if node_count < 2:
            continue
        peak = _receipt_peak_agg_tok_s(rec)
        if peak > best_tok_s:
            best_tok_s = peak
            best_path = p
    return best_path, (best_tok_s if best_path is not None else 0.0)


def render_monitor_svg(
    frame: MonitorFrame,
    *,
    view: str = "layers",
    tab: str = "tape",
    theme: str = "dark",
    lock: MonitorLockBaseline | None = None,
) -> str:
    """Render the Horizon monitor as a crisp pure-vector SVG (block glyphs become paths; text stays text)."""
    if tab == "gate5":
        return render_frame(frame.gate5_data(), output_format="svg", theme=theme, view=view)
    v = validate_view(view, default="layers")
    if v in TAPE_VIEWS and _HORIZON_TUI_AVAILABLE:
        cv = layout_monitor_tape_canvas(
            monitor_state_from_frame(frame, lock=lock),
            view=v,
            width=HORIZON_WIDTH,
            height=HORIZON_HEIGHT,
            mono=False,
            ply_mode="solid",
        )
    else:
        cv = _layout_horizon(frame, width=94, height=None, mono=False, ply_mode="solid")
    cap = frame.caption or f"./hybridafd monitor --model {frame.model}"
    return canvas_to_svg(
        cv,
        caption=cap,
        aria_label=f"HybridAFD monitor — {frame.model} Horizon",
        width_px=960,
        theme=theme,
    )


# =============================================================================
# Interactive TTY Loop & CLI Entrypoint
# =============================================================================
class _TerminalSession:
    """Guaranteed terminal state restoration across signals, suspend/resume, and exceptions."""

    def __init__(self, stdin: Any = None, stdout: Any = None, *, keys: bool = True) -> None:
        self.keys = keys
        self.stdin = sys.stdin if stdin is None else stdin
        self.stdout = sys.stdout if stdout is None else stdout
        self._fd: int | None = None
        self._orig_attrs: Any = None
        self._active = False
        self.resize_pending = False
        self.stop_requested = False
        self.suspend_pending = False
        self._prev_handlers: dict[int, Any] = {}

    def _enter_screen(self) -> None:
        if termios is not None and tty is not None and self._fd is not None and self._orig_attrs is not None:
            can_tty = True
            try:
                if hasattr(os, "tcgetpgrp") and os.tcgetpgrp(self._fd) != os.getpgrp():
                    can_tty = False
            except OSError:
                pass
            if can_tty:
                tty.setcbreak(self._fd)
        _safe_write(self.stdout, "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J\x1b[H")
        self.stdout.flush()
        self._active = True

    def _leave_screen(self) -> None:
        if not self._active:
            return
        try:
            if termios is not None and self._fd is not None and self._orig_attrs is not None:
                termios.tcsetattr(self._fd, termios.TCSANOW, self._orig_attrs)
        except Exception:
            pass
        try:
            _safe_write(self.stdout, "\x1b[?7h\x1b[?25h\x1b[?1049l")
            self.stdout.flush()
        except Exception:
            pass
        self._active = False

    def handle_pending_suspend(self) -> None:
        if not self.suspend_pending:
            return
        self.suspend_pending = False
        self._leave_screen()
        tstp_sig = getattr(signal, "SIGTSTP", None)
        if tstp_sig is not None:
            prev_h = signal.getsignal(tstp_sig)
            signal.signal(tstp_sig, signal.SIG_DFL)
            os.kill(os.getpid(), tstp_sig)
            signal.signal(tstp_sig, prev_h)
        # If resumed in background (`bg`), never enter alt-screen or paint over the shell.
        # In an orphaned process group the kernel discards SIGTSTP; bail out cleanly instead of spinning.
        discarded_stops = 0
        while not self.stop_requested and self._fd is not None and hasattr(os, "tcgetpgrp"):
            try:
                if os.tcgetpgrp(self._fd) == os.getpgrp():
                    break
            except OSError:
                break
            if tstp_sig is not None:
                t_before = time.monotonic()
                prev_h = signal.getsignal(tstp_sig)
                signal.signal(tstp_sig, signal.SIG_DFL)
                os.kill(os.getpid(), tstp_sig)
                signal.signal(tstp_sig, prev_h)
                if (time.monotonic() - t_before) < 0.01:
                    discarded_stops += 1
                    if discarded_stops >= 2:
                        self.stop_requested = True
                        break
                    time.sleep(0.05)
                else:
                    discarded_stops = 0
            else:
                self.stop_requested = True
                break
        if not self.stop_requested:
            self._enter_screen()
            self.resize_pending = True

    def __enter__(self) -> _TerminalSession:
        try:
            if termios is not None and self.keys:
                self._fd = self.stdin.fileno()
                self._orig_attrs = termios.tcgetattr(self._fd)
        except Exception:
            self._fd = None
            self._orig_attrs = None

        def _on_stop(_sig: int, _frm: Any) -> None:
            self.stop_requested = True

        def _on_winch(_sig: int, _frm: Any) -> None:
            self.resize_pending = True

        def _on_tstp(_sig: int, _frm: Any) -> None:
            self.suspend_pending = True

        def _on_cont(_sig: int, _frm: Any) -> None:
            self.resize_pending = True

        for sig_name, handler in (
            ("SIGINT", _on_stop),
            ("SIGTERM", _on_stop),
            ("SIGHUP", _on_stop),
            ("SIGQUIT", _on_stop),
            ("SIGWINCH", _on_winch),
            ("SIGTSTP", _on_tstp),
            ("SIGCONT", _on_cont),
        ):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        self._enter_screen()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._leave_screen()
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass

    def _read_byte_timeout(self, timeout_s: float) -> bytes:
        if self._fd is None:
            return b""
        ready, _, _ = select.select([self._fd], [], [], max(0.0, timeout_s))
        if not ready:
            return b""
        return os.read(self._fd, 1)

    def _drain_escape_seq(self) -> None:
        """Consume a CSI (`\\x1b[...`), OSC (`\\x1b]...BEL/ST`), or SS3 (`\\x1bO<ch>`) escape sequence."""
        nxt = self._read_byte_timeout(0.08)
        if not nxt:
            return
        if nxt == b"[":
            for _ in range(64):
                b = self._read_byte_timeout(0.08)
                if not b or (0x40 <= b[0] <= 0x7E):
                    return
        elif nxt == b"]":
            prev_esc = False
            for _ in range(128):
                b = self._read_byte_timeout(0.08)
                if not b or b == b"\x07":
                    return
                if prev_esc and b == b"\\":
                    return
                prev_esc = b == b"\x1b"
        elif nxt == b"O":
            self._read_byte_timeout(0.08)

    def read_key(self, timeout_s: float) -> str | None:
        self.handle_pending_suspend()
        if self._fd is None:
            time.sleep(max(0.0, timeout_s))
            return None
        try:
            ready, _, _ = select.select([self._fd], [], [], max(0.0, timeout_s))
            if not ready:
                return None
            raw = os.read(self._fd, 1)
            if not raw:
                return None
            if raw == b"\x1b":
                self._drain_escape_seq()
                return None
            return raw.decode("utf-8", errors="ignore")
        except InterruptedError:
            self.handle_pending_suspend()
            return None
        except OSError:
            return None

    def paint(self, text: str) -> None:
        # Flicker-free repaint with per-line clear-to-EOL, clear-to-EOS, and NO trailing newline (prevents 24-row scroll!).
        body = "\n".join(line + "\x1b[K" for line in text.splitlines())
        _safe_write(self.stdout, "\x1b[H" + body + "\x1b[J")
        self.stdout.flush()


def _raw_terminal_size() -> tuple[int, int] | None:
    """Return actual `(columns, lines)` of stdout TTY without clamping, or None if unavailable."""
    try:
        sz = os.get_terminal_size(sys.stdout.fileno())
        return int(sz.columns), int(sz.lines)
    except Exception:
        return None


def _render_too_small(cols: int, rows: int, color_mode: str, theme: str) -> str:
    """Render a strictly clipped resize notice for terminals smaller than 72×16."""
    c = max(1, int(cols))
    r = max(1, int(rows))
    raw_lines = [
        ("HybridAFD monitor", "INK1", True),
        (f"Terminal {c}×{r} — resize to ≥ 72×16", "WARN", False),
        ("Press q to quit", "INK3", False),
    ]
    out: list[str] = []
    for txt, tok, bld in raw_lines[:r]:
        clipped = txt[:c]
        out.append(style_text(clipped, tok, color_mode, bold=bld, theme=theme))
    return "\n".join(out)


def _next_theme(cur: str) -> str:
    if cur == "dark":
        return "light"
    return "dark"


def _next_ply_mode(cur: str) -> str:
    return "rows" if cur == "solid" else "solid"


def _detect_width(explicit: int | None) -> int:
    if explicit is not None:
        return max(72, int(explicit))
    try:
        return max(72, int(os.get_terminal_size(sys.stdout.fileno()).columns))
    except Exception:
        pass
    try:
        cols = shutil.get_terminal_size(fallback=(96, 24)).columns
        return max(72, int(cols))
    except Exception:
        return 96


def _detect_height(explicit: int | None) -> int | None:
    if explicit is not None:
        return max(16, int(explicit))
    try:
        return max(16, int(os.get_terminal_size(sys.stdout.fileno()).lines))
    except Exception:
        pass
    try:
        return max(16, int(shutil.get_terminal_size(fallback=(96, 24)).lines))
    except Exception:
        return None


_ACTIVE_STATS_KEYS = (
    "local_layers",
    "remote_layers",
    "gpu_vram_used_bytes",
    "gpu_vram_total_bytes",
    "window_calls",
    "us_l0_to_k",
    "afd_steps",
    "avg_decode_wire_rtt_us",
)


def _is_active_stats_payload(payload: Any) -> bool:
    """Return True only for an active, well-formed `/afd_stats` telemetry payload."""
    if not isinstance(payload, dict):
        return False
    if payload.get("active") is False or payload.get("active") == 0:
        return False
    if payload.get("ok") is False or payload.get("ok") == 0:
        return False
    if "error" in payload:
        return False
    if payload.get("stats_schema") is None:
        return False
    return any(k in payload for k in _ACTIVE_STATS_KEYS)


def _poll_stats_with_fallback(
    stats_url: str,
    fallback_stats_url: str,
    *,
    api_key: str,
    explicit_stats_port: bool,
) -> tuple[dict[str, Any] | None, bool, str | None]:
    stats, st_err = http_get_json(stats_url, api_key=api_key, timeout=1.0)
    if stats is not None and not _is_active_stats_payload(stats):
        stats = None
    stats_ok = stats is not None
    if not stats_ok and not explicit_stats_port and fallback_stats_url != stats_url:
        alt_stats, alt_err = http_get_json(fallback_stats_url, api_key=api_key, timeout=0.6)
        if _is_active_stats_payload(alt_stats):
            stats = alt_stats
            stats_ok = True
            st_err = None
        elif not st_err and alt_err:
            st_err = alt_err
    return stats, stats_ok, st_err


def _run_eval(args, interval, view):
    """Dispatch before endpoint, lock, worker or live theme detection."""
    path = args.eval
    if not path or getattr(args, "replay", None) is not None or getattr(args, "tab", None) == "gate5":
        raise HybridAFDError("ERR_INVALID_ARGS", "--eval needs a file or - and cannot use --replay or --tab gate5.")
    if not _HORIZON_TUI_AVAILABLE and (not getattr(args, "json", False) or getattr(args, "render_svg", None)):
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", "The Horizon renderer is unavailable.")
    tail = EvalTail(path, interval=interval)
    pipe = path == "-"
    svg = getattr(args, "render_svg", None)
    want_json = getattr(args, "json", False)
    width, height = getattr(args, "width", None), getattr(args, "height", None)
    interactive = (not any((svg, want_json, getattr(args, "once", False), getattr(args, "no_tui", False)))
                   and os.environ.get("TERM", "").lower() != "dumb" and sys.stdout.isatty()
                   and (pipe or sys.stdin.isatty()))
    if interactive and hasattr(os, "tcgetpgrp"):
        try:
            interactive = os.tcgetpgrp(sys.stdout.fileno()) == os.getpgrp()
        except OSError:
            pass
    color = "none"
    if interactive and not os.environ.get("NO_COLOR"):
        color = detect_color_mode(sys.stdout, requested=getattr(args, "color", "auto"))
    theme, _ = detect_theme_with_confidence(sys.stdout, requested=getattr(args, "theme", "auto"), probe_osc11=False)
    show_help = False

    def draw():
        size = _raw_terminal_size() if interactive else None
        return render_frame(tail.state, view=view, color_mode=color, theme=theme, show_help=show_help,
                            width=width if width is not None else size[0] if size else HORIZON_WIDTH,
                            height=height if height is not None else size[1] if size else HORIZON_HEIGHT)

    if interactive:
        tail.state.source = "stdin" if pipe else f"✓ {1/interval:g}Hz"
        with _TerminalSession(keys=not pipe) as term:
            deadline = 0.0
            while not term.stop_requested:
                now = time.monotonic()
                if not tail.state.paused and now >= deadline:
                    if pipe:
                        try:
                            ready = select.select([tail.stream], [], [], 0)[0]
                        except (OSError, ValueError, TypeError):
                            ready = True
                        if ready:
                            tail.poll()
                        else:
                            tail.more = False
                            tail.feed(b"", now)
                    else:
                        tail.poll()
                    deadline = now if tail.more else now + interval
                term.paint(draw())
                if tail.state.eof:
                    break
                term.resize_pending = False
                while not term.stop_requested and not term.resize_pending:
                    remaining = .25 if tail.state.paused else deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if pipe:
                        term.handle_pending_suspend()
                        time.sleep(min(remaining, .1))
                        continue
                    key = term.read_key(min(remaining, .1))
                    if not key:
                        continue
                    key = key.lower()
                    if key in ("q", "\x03"):
                        term.stop_requested = True
                    elif key == "p":
                        tail.state.paused = not tail.state.paused
                    elif key in ("s", "c", "n", "f"):
                        tail.session.select(key)
                    elif key == "t":
                        theme = _next_theme(theme)
                    elif key == "?":
                        show_help = not show_help
                    break
    else:
        tail.poll()
        while tail.more:
            tail.poll()
    payload = tail.state.summary()
    if svg:
        out = Path(svg)
        try:
            if not pipe and out.exists() and out.samefile(path):
                raise HybridAFDError("ERR_INVALID_ARGS", "The SVG output must differ from the input stream.")
            text = render_frame(tail.state, output_format="svg", theme=theme)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        except OSError as exc:
            raise HybridAFDError("ERR_CONFIG_NOT_FOUND", "Cannot write the evaluation SVG.") from exc
        return dict(ok=True, mode="render_svg", output=str(out), bytes=len(text.encode()), frame=payload)
    if not want_json:
        if not interactive or tail.state.eof:
            _safe_write(sys.stdout, draw() + "\n")
            sys.stdout.flush()
        payload["_banner_printed"] = True
    return payload


def run_monitor_cmd(args: Any) -> dict[str, Any]:
    """Execute `./hybridafd monitor` (live 2 Hz TUI, --once, --json, --replay, or --render-svg)."""
    replay_path = getattr(args, "replay", None)
    render_svg_path = getattr(args, "render_svg", None)
    want_json = bool(getattr(args, "json", False))
    once_flag = bool(getattr(args, "once", False))
    no_tui = bool(getattr(args, "no_tui", False))
    raw_view = getattr(args, "view", None)
    explicit_view = validate_view(raw_view, default="layers") if raw_view is not None else None
    window_s = int(getattr(args, "window", 3) or 3)
    if window_s not in WINDOW_CHOICES:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--window must be one of {WINDOW_CHOICES} (got {window_s}).")
    raw_interval = getattr(args, "interval", DEFAULT_POLL_INTERVAL)
    poll_interval_s = DEFAULT_POLL_INTERVAL if raw_interval is None else float(raw_interval)
    if not math.isfinite(poll_interval_s) or poll_interval_s < MIN_POLL_INTERVAL or poll_interval_s > MAX_POLL_INTERVAL:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--interval must be between {MIN_POLL_INTERVAL} and {MAX_POLL_INTERVAL} seconds (got {raw_interval}).",
        )
    if getattr(args, "eval", None) is not None:
        return _run_eval(args, poll_interval_s, explicit_view or "layers")
    tab = getattr(args, "tab", None) or "tape"
    if tab not in ("gate5", "tape") or (tab == "gate5" and not _HORIZON_TUI_AVAILABLE):
        raise HybridAFDError("ERR_INVALID_ARGS", "Unknown or unavailable monitor tab.")
    lock_raw = getattr(args, "lock", None)
    lock_baseline = load_monitor_lock_baseline(lock_raw) if (lock_raw and load_monitor_lock_baseline is not None) else None
    width_opt = getattr(args, "width", None)
    height_opt = getattr(args, "height", None)
    color_req = str(getattr(args, "color", "auto") or "auto")
    if no_tui and color_req == "auto":
        color_req = "none"
    theme_req = str(getattr(args, "theme", "auto") or "auto")
    ply_req = "rows" if getattr(args, "separate_rows", False) else str(getattr(args, "ply_mode", None) or "auto")
    if ply_req not in ("auto",) + PLY_MODES:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--ply-mode must be one of {('auto',) + PLY_MODES} (got {ply_req}).")
    ply_mode = detect_ply_mode(requested=ply_req)
    local_swap_mode = str(getattr(args, "local_swap_guard", None) or "auto").strip().lower()
    if local_swap_mode not in ("auto", "on", "off"):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--local-swap-guard must be one of ('auto', 'on', 'off') (got {local_swap_mode}).")
    is_dumb = os.environ.get("TERM", "").strip().lower() == "dumb"
    is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)()) and bool(getattr(sys.stdin, "isatty", lambda: False)())
    is_fg = True
    if is_tty and hasattr(os, "tcgetpgrp"):
        try:
            is_fg = os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
        except OSError:
            is_fg = True
    interactive = is_tty and is_fg and not once_flag and not no_tui and not is_dumb
    # Default view: `layers` everywhere (live interactive TTY, --once, --replay, --render-svg);
    # pressing `v` cycles cleanly through layers -> spectrum -> quiet -> delta.
    cur_view = explicit_view if explicit_view is not None else "layers"
    # One-shot prints are never cut to the terminal height; only an explicit --height compacts them.
    def _width():
        return width_opt if tab == "gate5" and width_opt is not None else _detect_width(width_opt)

    def _height():
        return height_opt if tab == "gate5" and height_opt is not None else _detect_height(height_opt)

    once_height = _height() if height_opt is not None else None
    if tab == "gate5" and (no_tui or is_dumb or not is_tty or os.environ.get("NO_COLOR")):
        color_req = "none"

    def _resolve_tui_theme(cmode: str) -> str:
        # Skip live OSC 11 probing on non-interactive/--once runs (never leak replies into shell input).
        theme_hint, confirmed = detect_theme_with_confidence(
            sys.stdout,
            requested=theme_req,
            probe_osc11=(interactive and cmode != "none"),
        )
        return theme_hint if confirmed else "dark"

    def _render_interactive(frm: MonitorFrame, cmode: str, theme: str, show_help: bool, pmode: str, view_name: str) -> str:
        if width_opt is None and height_opt is None:
            raw_sz = _raw_terminal_size()
            if raw_sz is not None and (raw_sz[0] < 72 or raw_sz[1] < 16):
                return _render_too_small(raw_sz[0], raw_sz[1], cmode, theme)
        return render_monitor_text(
            frm,
            width=_width(),
            height=_height(),
            color_mode=cmode,
            theme=theme,
            show_help=show_help,
            ply_mode=pmode,
            view=view_name,
            tab=tab, lock=lock_baseline,
        )

    # 1. Zero-hardware --replay mode
    if replay_path:
        frame = frame_from_receipt(replay_path)
        expected_model = getattr(args, "model", None)
        if frame.gate5 and expected_model:
            frame.gate5 = frame.gate5.for_model(expected_model)
        if render_svg_path:
            svg_out = Path(render_svg_path)
            if svg_out.exists() and svg_out.samefile(replay_path):
                raise HybridAFDError("ERR_INVALID_ARGS", "The SVG output must differ from the input receipt.")
            svg_out.parent.mkdir(parents=True, exist_ok=True)
            svg_view = explicit_view or "layers"
            svg_text = render_monitor_svg(frame, view=svg_view, tab=tab, lock=lock_baseline, theme=theme_req if tab == "gate5" and theme_req == "light" else "dark")
            svg_out.write_text(svg_text, encoding="utf-8")
            return {
                "ok": True,
                "mode": "render_svg",
                "output": str(svg_out),
                "bytes": len(svg_text.encode("utf-8")),
                "frame": frame.to_dict(tab),
            }
        if want_json:
            return {"ok": True, **frame.to_dict(tab)}
        cmode = detect_color_mode(sys.stdout, requested=color_req)
        if not interactive:
            resolved_theme = _resolve_tui_theme(cmode)
            _safe_write(
                sys.stdout,
                render_monitor_text(
                    frame,
                    width=_width(),
                    height=once_height,
                    color_mode=cmode,
                    theme=resolved_theme,
                    ply_mode=ply_mode,
                    view=cur_view,
                    tab=tab, lock=lock_baseline,
                ) + "\n",
            )
            sys.stdout.flush()
            return {"ok": True, "_banner_printed": True, **frame.to_dict(tab)}
        # Interactive replay preview cycling real measured phases (q quit, p pause, v view, r rows, t theme, ? keys)
        replay_seq = replay_frames_from_receipt(replay_path)
        if expected_model:
            for item, _ in replay_seq:
                if item.gate5:
                    item.gate5 = item.gate5.for_model(expected_model)
        phase_idx = 0
        show_help = False
        paused = False
        with _TerminalSession() as term:
            # Probe theme inside cbreak session so ECHO stays continuously off (no echo race at handoff).
            resolved_theme = _resolve_tui_theme(cmode)
            phase_deadline = time.monotonic() + replay_seq[0][1]
            while not term.stop_requested:
                cur_frame, cur_hold = replay_seq[phase_idx]
                display_frame = dataclasses.replace(cur_frame, state="PAUSED") if paused else cur_frame
                term.paint(_render_interactive(display_frame, cmode, resolved_theme, show_help, ply_mode, cur_view))
                term.resize_pending = False
                while not term.stop_requested and not term.resize_pending:
                    now = time.monotonic()
                    if not paused and len(replay_seq) > 1 and now >= phase_deadline:
                        phase_idx = (phase_idx + 1) % len(replay_seq)
                        phase_deadline = now + replay_seq[phase_idx][1]
                        break
                    wait_s = 0.15 if paused else min(0.15, max(0.01, phase_deadline - now))
                    key = term.read_key(wait_s)
                    if key in ("q", "Q", "\x03"):
                        term.stop_requested = True
                        break
                    if key in ("p", "P"):
                        paused = not paused
                        if not paused:
                            phase_deadline = time.monotonic() + cur_hold
                        break
                    if key in ("g", "G") and _HORIZON_TUI_AVAILABLE:
                        tab = "gate5" if tab == "tape" else "tape"
                        break
                    if key in ("v", "V"):
                        cur_view = next_view(cur_view)
                        break
                    if key in (" ", "n", "N") and len(replay_seq) > 1:
                        phase_idx = (phase_idx + 1) % len(replay_seq)
                        phase_deadline = time.monotonic() + replay_seq[phase_idx][1]
                        break
                    if key in ("r", "R"):
                        ply_mode = _next_ply_mode(ply_mode)
                        break
                    if key in ("t", "T"):
                        resolved_theme = _next_theme(resolved_theme)
                        break
                    if key == "?":
                        show_help = not show_help
                        break
        return {"ok": True, "_banner_printed": True, **frame.to_dict(tab)}

    # 2. Live telemetry mode
    api_health_url, api_metrics_url, stats_url, api_p, stats_p = resolve_monitor_endpoints(
        coordinator=getattr(args, "coordinator", None),
        port=getattr(args, "port", None),
        stats_port=getattr(args, "stats_port", None),
    )
    api_key = str(
        getattr(args, "api_key", None)
        or os.environ.get("HYBRIDAFD_COORDINATOR_API_KEY")
        or os.environ.get("HYBRIDAFD_API_KEY")
        or ""
    ).strip()
    worker_token = str(getattr(args, "token", None) or os.environ.get("HYBRIDAFD_TOKEN") or "").strip()
    worker_specs = [str(w).strip() for w in (getattr(args, "worker", None) or []) if str(w).strip()]
    worker_clients = [WorkerProbeClient(*parse_worker_spec(spec, idx), token=worker_token) for idx, spec in enumerate(worker_specs)]

    explicit_stats_port = getattr(args, "stats_port", None) is not None
    fallback_stats_url = api_health_url.rsplit("/health", 1)[0] + "/afd_stats"
    engine = MonitorEngine(
        model_slug=getattr(args, "model", None),
        window_s=window_s,
        poll_interval_s=poll_interval_s,
        api_url=api_health_url,
        stats_url=stats_url,
        local_swap_mode=local_swap_mode,
        standalone=bool(getattr(args, "standalone", False)),
    )

    last_worker_poll_mono: float | None = None
    cached_w_health: dict[str, dict[str, Any]] = {}
    cached_w_meta: dict[str, dict[str, Any]] = {}
    cached_has_local_worker_socket: bool = False

    def _poll_once(paused: bool = False, once_mode: bool = False) -> MonitorFrame:
        nonlocal last_worker_poll_mono, cached_w_health, cached_w_meta, cached_has_local_worker_socket
        now_m = time.monotonic()
        stats, stats_ok, st_err = _poll_stats_with_fallback(
            stats_url,
            fallback_stats_url,
            api_key=api_key,
            explicit_stats_port=explicit_stats_port,
        )
        health, _h_err = http_get_json(api_health_url, api_key=api_key, timeout=0.8)
        api_ok = health is not None
        metrics: dict[str, float] | None = None
        live_obj = health.get("live") if isinstance(health, dict) and isinstance(health.get("live"), dict) else health
        has_live_tps = isinstance(live_obj, dict) and isinstance(live_obj.get("decode_tokens_per_second"), (int, float))
        if not has_live_tps:
            mtxt, _ = http_get_text(api_metrics_url, api_key=api_key, timeout=0.8)
            if mtxt:
                metrics = parse_prometheus_metrics(mtxt)
                api_ok = True
        # Throttle Mac worker AFD_OP_HEALTH sockets to >= 1 Hz (zero extra worker load at 2 Hz / 4 Hz poll!)
        if once_mode or last_worker_poll_mono is None or (now_m - last_worker_poll_mono) >= 1.0:
            w_health: dict[str, dict[str, Any]] = {}
            w_meta: dict[str, dict[str, Any]] = {}
            for wc in worker_clients:
                wh, _ = wc.poll()
                w_health[wc.label] = wh or {}
                w_meta[wc.label] = {"model_info": wc.model_info, "worker_info": wc.worker_info}
            cached_w_health = w_health
            cached_w_meta = w_meta
            # For loopback --worker targets (which may be an `ssh -L` tunnel), require worker_pid
            # to match a live local catalog Metal worker; own-LAN-IP local peers (non-loopback) are always local.
            has_non_loopback_local = any(wc.is_local_peer and not wc.is_loopback_peer for wc in worker_clients)
            has_loopback_local = False
            if not has_non_loopback_local and any(wc.is_local_peer and wc.is_loopback_peer for wc in worker_clients):
                local_pids = local_mac_worker_pids()
                has_loopback_local = any(
                    wc.is_local_peer
                    and wc.is_loopback_peer
                    and isinstance(cached_w_health.get(wc.label), dict)
                    and _int_opt(cached_w_health[wc.label], "worker_pid") in local_pids
                    for wc in worker_clients
                )
            cached_has_local_worker_socket = has_non_loopback_local or has_loopback_local
            last_worker_poll_mono = now_m
        return engine.ingest(
            now_mono=time.monotonic(),
            stats=stats,
            stats_ok=stats_ok,
            health=health,
            api_ok=api_ok,
            metrics=metrics,
            workers=cached_w_health,
            worker_meta=cached_w_meta,
            paused=paused,
            once_mode=once_mode,
            has_local_worker_socket=cached_has_local_worker_socket,
            stats_err=st_err,
        )

    def _snapshot():
        if tab == "tape":
            return _poll_once(once_mode=True)
        # A lifetime sample cannot establish a decode delta.
        _poll_once()
        time.sleep(poll_interval_s)
        return _poll_once()

    try:
        if render_svg_path:
            frame = _snapshot()
            svg_out = Path(render_svg_path)
            svg_out.parent.mkdir(parents=True, exist_ok=True)
            svg_view = explicit_view or "layers"
            svg_text = render_monitor_svg(frame, view=svg_view, tab=tab, lock=lock_baseline, theme=theme_req if tab == "gate5" and theme_req == "light" else "dark")
            svg_out.write_text(svg_text, encoding="utf-8")
            return {
                "ok": True,
                "mode": "render_svg",
                "output": str(svg_out),
                "bytes": len(svg_text.encode("utf-8")),
                "api_port": api_p,
                "stats_port": stats_p,
                "frame": frame.to_dict(tab),
            }
        if want_json:
            frame = _snapshot()
            return {"ok": True, "api_port": api_p, "stats_port": stats_p, **frame.to_dict(tab)}
        cmode = detect_color_mode(sys.stdout, requested=color_req)
        if not interactive:
            resolved_theme = _resolve_tui_theme(cmode)
            frame = _snapshot()
            _safe_write(
                sys.stdout,
                render_monitor_text(
                    frame,
                    width=_width(),
                    height=once_height,
                    color_mode=cmode,
                    theme=resolved_theme,
                    ply_mode=ply_mode,
                    view=cur_view,
                    tab=tab, lock=lock_baseline,
                ) + "\n",
            )
            sys.stdout.flush()
            return {"ok": True, "_banner_printed": True, "api_port": api_p, "stats_port": stats_p, **frame.to_dict(tab)}

        # Interactive 2 Hz (default) TUI loop
        paused = False
        show_help = False
        last_frame: MonitorFrame | None = None
        next_poll = 0.0
        with _TerminalSession() as term:
            # Probe theme inside cbreak session so ECHO stays continuously off (no echo race at handoff).
            resolved_theme = _resolve_tui_theme(cmode)
            while not term.stop_requested:
                now = time.monotonic()
                if (not paused and now >= next_poll) or last_frame is None:
                    last_frame = _poll_once(paused=paused, once_mode=False)
                    next_poll = time.monotonic() + poll_interval_s
                if last_frame is not None:
                    display_frame = dataclasses.replace(last_frame, state="PAUSED") if paused else last_frame
                    term.paint(_render_interactive(display_frame, cmode, resolved_theme, show_help, ply_mode, cur_view))
                term.resize_pending = False
                deadline = next_poll if not paused else time.monotonic() + 0.25
                while not term.stop_requested and not term.resize_pending:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    key = term.read_key(min(0.10, rem))
                    if key in ("q", "Q", "\x03"):
                        term.stop_requested = True
                        break
                    if key in ("p", "P"):
                        paused = not paused
                        if not paused:
                            next_poll = min(next_poll, time.monotonic() + MIN_POLL_INTERVAL)
                        break
                    if key in ("g", "G") and _HORIZON_TUI_AVAILABLE:
                        tab = "gate5" if tab == "tape" else "tape"
                        break
                    if key in ("v", "V"):
                        cur_view = next_view(cur_view)
                        break
                    if key in ("w", "W"):
                        new_w = engine.cycle_window()
                        if last_frame is not None:
                            last_frame = dataclasses.replace(last_frame, window_s=new_w, window_label=f"{new_w}s avg")
                        next_poll = min(next_poll, time.monotonic() + MIN_POLL_INTERVAL)
                        break
                    if key in ("r", "R"):
                        ply_mode = _next_ply_mode(ply_mode)
                        break
                    if key in ("t", "T"):
                        resolved_theme = _next_theme(resolved_theme)
                        break
                    if key == "?":
                        show_help = not show_help
                        break
        return {
            "ok": True,
            "_banner_printed": True,
            "api_port": api_p,
            "stats_port": stats_p,
            **(last_frame.to_dict(tab) if last_frame is not None else {}),
        }
    finally:
        for wc in worker_clients:
            wc.close()


def format_monitor_human(payload: dict[str, Any]) -> str:
    if payload.get("mode") == "render_svg":
        return f"Rendered HybridAFD monitor SVG -> {payload.get('output')} ({payload.get('bytes')} bytes)"
    return json.dumps(payload, indent=2)
