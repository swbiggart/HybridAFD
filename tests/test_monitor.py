#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `./hybridafd monitor`, `cli/ports.py`, and `cli/palette.py`."""
from __future__ import annotations

import dataclasses
import io
import json
import re
import socket
import struct
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli import monitor_cmd as mon  # noqa: E402
from cli import palette as pal  # noqa: E402
from cli import ports as ports_mod  # noqa: E402
from cli.errors import HybridAFDError  # noqa: E402
from cli.main import main as cli_main  # noqa: E402

HERO_RECEIPT = REPO_ROOT / "benchmarks" / "receipts" / "workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json"


class _FakeTTY(io.StringIO):
    def __init__(self, tty_flag: bool) -> None:
        super().__init__()
        self._tty = tty_flag

    def isatty(self) -> bool:
        return self._tty


class TestPortsContract(unittest.TestCase):
    def test_port_constants_and_auto_derivation(self) -> None:
        self.assertEqual(ports_mod.DEFAULT_API_PORT, 28130)
        self.assertEqual(ports_mod.DEFAULT_STATS_PORT, 28131)
        self.assertEqual(ports_mod.DEFAULT_WORKER_PORT, 29950)
        self.assertEqual(ports_mod.DEFAULT_RDMA_PORT, 29960)
        self.assertEqual(ports_mod.DEFAULT_TP_PORT, 29970)
        self.assertEqual(ports_mod.default_stats_port(), 28131)
        self.assertEqual(ports_mod.default_stats_port(28130), 28131)
        self.assertEqual(ports_mod.default_stats_port(29000), 29001)
        with self.assertRaises(ValueError):
            ports_mod.default_stats_port(0)
        with self.assertRaises(ValueError):
            ports_mod.default_stats_port(65535)

    def test_cross_file_port_lockstep(self) -> None:
        backend_zig = (REPO_ROOT / "coordinators" / "deepseek_v41" / "backend.zig").read_text(encoding="utf-8")
        cuda_afd_zig = (REPO_ROOT / "coordinators" / "deepseek_v41" / "cuda_afd.zig").read_text(encoding="utf-8")
        dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")

        self.assertRegex(backend_zig, rf"stats_port:\s*u16\s*=\s*{ports_mod.DEFAULT_STATS_PORT}\b")
        self.assertRegex(backend_zig, rf"peer_port:\s*u16\s*=\s*{ports_mod.DEFAULT_WORKER_PORT}\b")
        self.assertIn(f'envU32("AFD_STATS_PORT", {ports_mod.DEFAULT_STATS_PORT})', cuda_afd_zig)
        self.assertIn(f'envU32("AFD_PEER_PORT", {ports_mod.DEFAULT_WORKER_PORT})', cuda_afd_zig)
        self.assertRegex(dockerfile, re.compile(rf"^EXPOSE\s+{ports_mod.DEFAULT_API_PORT}\s*$", re.MULTILINE))
        self.assertNotIn("COPY dashboard/", dockerfile)
        self.assertIn(f"${{API_PORT:-{ports_mod.DEFAULT_API_PORT}}}", compose)
        self.assertIn("AFD_STATS_PORT=${AFD_STATS_PORT:-}", compose)
        self.assertIn(f"${{AFD_PEER_PORT:-{ports_mod.DEFAULT_WORKER_PORT}}}", compose)
        self.assertIn(f"${{AFD_TP_PORT:-{ports_mod.DEFAULT_TP_PORT}}}", compose)

        # Verify docker/entrypoint.sh derives AFD_STATS_PORT = api_port + 1 when unset
        entrypoint = (REPO_ROOT / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
        self.assertIn('AFD_STATS_PORT="$(( _api_port + 1 ))"', entrypoint)

    def test_monitor_endpoint_resolution(self) -> None:
        h, m, s, ap, sp = mon.resolve_monitor_endpoints()
        self.assertEqual((ap, sp), (28130, 28131))
        self.assertEqual(h, "http://127.0.0.1:28130/health")
        self.assertEqual(m, "http://127.0.0.1:28130/metrics")
        self.assertEqual(s, "http://127.0.0.1:28131/afd_stats")

        h2, _, s2, ap2, sp2 = mon.resolve_monitor_endpoints(coordinator="http://192.0.2.10:29200")
        self.assertEqual((ap2, sp2), (29200, 29201))
        self.assertEqual(h2, "http://192.0.2.10:29200/health")
        self.assertEqual(s2, "http://192.0.2.10:29201/afd_stats")

        _, _, s3, ap3, sp3 = mon.resolve_monitor_endpoints(port=29200, stats_port=29999)
        self.assertEqual((ap3, sp3), (29200, 29999))
        self.assertEqual(s3, "http://127.0.0.1:29999/afd_stats")

        with self.assertRaises(HybridAFDError):
            mon.resolve_monitor_endpoints(port=65535)
        with self.assertRaises(HybridAFDError):
            mon.resolve_monitor_endpoints(coordinator="ftp://127.0.0.1:28130")
        with self.assertRaises(HybridAFDError):
            mon.resolve_monitor_endpoints(coordinator="http://127.0.0.1:notaport")
        with self.assertRaises(HybridAFDError):
            mon.parse_worker_spec("::1", 0)
        h_v6, _, s_v6, ap_v6, sp_v6 = mon.resolve_monitor_endpoints(coordinator="::1")
        self.assertEqual((ap_v6, sp_v6), (28130, 28131))
        self.assertEqual(h_v6, "http://[::1]:28130/health")
        self.assertEqual(s_v6, "http://[::1]:28131/afd_stats")


class TestPaletteContract(unittest.TestCase):
    def test_all_tokens_valid_hex_ansi256_and_ansi16(self) -> None:
        hex_rx = re.compile(r"^#[0-9A-F]{6}$")
        self.assertGreaterEqual(len(pal.TOKENS), 25)
        for name, tok in pal.TOKENS.items():
            self.assertEqual(name, tok.name)
            self.assertRegex(tok.hex, hex_rx, f"Invalid hex for {name}: {tok.hex}")
            self.assertIsInstance(tok.ansi256, int)
            self.assertTrue(0 <= tok.ansi256 <= 255, f"Out-of-range ansi256 for {name}: {tok.ansi256}")
            self.assertIn(tok.ansi16, pal.ANSI16_SGR, f"Invalid ansi16 for {name}: {tok.ansi16}")
            # Never emit background SGR escapes
            for mode in ("truecolor", "256", "16"):
                esc = pal.fg_escape(name, mode)
                self.assertNotIn("48;", esc)

    def test_color_detection_order(self) -> None:
        tty_yes = _FakeTTY(True)
        tty_no = _FakeTTY(False)
        self.assertEqual(pal.detect_color_mode(tty_yes, {"NO_COLOR": "1", "COLORTERM": "truecolor"}), "none")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "dumb", "COLORTERM": "truecolor"}), "none")
        self.assertEqual(pal.detect_color_mode(tty_no, {"COLORTERM": "truecolor", "TERM": "xterm-256color"}), "none")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"COLORTERM": "truecolor", "TERM": "xterm-256color"}), "truecolor")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"COLORTERM": "24bit", "TERM": "xterm"}), "truecolor")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM_PROGRAM": "iTerm.app", "TERM": "xterm-256color"}), "truecolor")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"ITERM_SESSION_ID": "w0t0p0:abc", "TERM": "xterm"}), "truecolor")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"KITTY_WINDOW_ID": "1", "TERM": "xterm"}), "truecolor")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM_PROGRAM": "WezTerm", "TERM": "xterm-256color"}), "truecolor")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"NO_COLOR": "1", "TERM_PROGRAM": "iTerm.app", "ITERM_SESSION_ID": "1"}), "none")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "xterm-256color"}), "256")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "xterm"}), "16")

    def test_rank_ply_tokens_and_wcag_contrast(self) -> None:
        hex_rx = re.compile(r"^#[0-9A-F]{6}$")
        rank_names = ("CUDA_0", "CUDA_1", "CUDA_1_INK", "METAL_0", "METAL_1", "METAL_1_INK")
        for theme, tokens in pal.TUI_THEMES.items():
            bg = pal.TUI_NOMINAL_BG[theme]
            for name, tok in tokens.items():
                self.assertEqual(name, tok.name)
                self.assertRegex(tok.hex, hex_rx, f"{theme}.{name}")
                self.assertTrue(0 <= tok.ansi256 <= 255, f"{theme}.{name}")
                self.assertIn(tok.ansi16, pal.ANSI16_SGR, f"{theme}.{name}")
                for mode in ("truecolor", "256", "16"):
                    self.assertNotIn("48;", pal.fg_escape(name, mode, theme=theme))
            for name in rank_names:
                self.assertIn(name, tokens, f"{theme} missing {name}")
            for fam in ("CUDA", "METAL"):
                r0, r1, r1_ink = tokens[f"{fam}_0"].hex, tokens[f"{fam}_1"].hex, tokens[f"{fam}_1_INK"].hex
                # Ranks must read as two shades (>= 2:1), in both themes and for both backends
                self.assertGreaterEqual(pal.contrast_ratio(r0, r1), 2.0, f"{theme} {fam} rank separation")
                # Fills are graphical objects: >= 3:1 against the plane (WCAG 1.4.11)
                self.assertGreaterEqual(pal.contrast_ratio(r0, bg), 3.0, f"{theme} {fam} rank-0 fill")
                self.assertGreaterEqual(pal.contrast_ratio(r1, bg), 3.0, f"{theme} {fam} rank-1 fill")
                # Row labels are small text: >= 4.5:1 (WCAG 1.4.3 AA)
                self.assertGreaterEqual(pal.contrast_ratio(r0, bg), 4.5, f"{theme} {fam} rank-0 label")
                self.assertGreaterEqual(pal.contrast_ratio(r1_ink, bg), 4.5, f"{theme} {fam} rank-1 label")
                # 16-color terminals still get two distinct SGR codes per backend
                self.assertNotEqual(tokens[f"{fam}_0"].ansi16, tokens[f"{fam}_1"].ansi16, f"{theme} {fam}")
                self.assertNotEqual(tokens[f"{fam}_0"].ansi256, tokens[f"{fam}_1"].ansi256, f"{theme} {fam}")
            for ink in ("INK1", "INK2", "INK3", "CYAN"):
                self.assertGreaterEqual(pal.contrast_ratio(tokens[ink].hex, bg), 4.5, f"{theme} {ink}")
        # Rank 0 is the bright shade on dark planes and the deep shade on light planes
        dark, light = pal.TUI_DARK_TOKENS, pal.TUI_LIGHT_TOKENS
        for fam in ("CUDA", "METAL"):
            self.assertGreater(pal.relative_luminance(dark[f"{fam}_0"].hex), pal.relative_luminance(dark[f"{fam}_1"].hex))
            self.assertLess(pal.relative_luminance(light[f"{fam}_0"].hex), pal.relative_luminance(light[f"{fam}_1"].hex))
        self.assertAlmostEqual(pal.contrast_ratio("#000000", "#FFFFFF"), 21.0, places=3)
        self.assertAlmostEqual(pal.contrast_ratio("#777777", "#777777"), 1.0, places=6)
        # Rank tokens are TUI-only: the canonical card palette is unchanged
        for name in rank_names:
            self.assertNotIn(name, pal.TOKENS)

    def test_card_svg_imports_shared_palette_in_lab(self) -> None:
        card_svg_path = REPO_ROOT / "dashboard" / "card_svg.py"
        if not card_svg_path.is_file():
            self.skipTest("dashboard/card_svg.py is lab-only (not exported in public tree)")
        txt = card_svg_path.read_text(encoding="utf-8")
        self.assertIn("from cli.palette import", txt)
        self.assertNotIn("B1 Refined", txt)
        dash_dir = str(REPO_ROOT / "dashboard")
        if dash_dir not in sys.path:
            sys.path.insert(0, dash_dir)
        import card_svg  # type: ignore

        for name, tok in pal.TOKENS.items():
            attr = f"C_{name}"
            self.assertTrue(hasattr(card_svg, attr), f"card_svg missing {attr}")
            self.assertEqual(getattr(card_svg, attr), tok.css, f"card_svg.{attr} drifted from cli.palette")


class TestMonitorReplayAndRender(unittest.TestCase):
    def test_replay_5_phase_staircase_and_step_identity(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        self.assertEqual(frame.mode, "replay")
        self.assertEqual(frame.model, "deepseek-v41-flash")
        self.assertEqual(frame.local_layers, 22)
        self.assertEqual(frame.total_layers, 40)
        self.assertEqual(frame.ep_world, 2)
        self.assertEqual(frame.tp_size, 2)
        self.assertAlmostEqual(frame.tok_s or 0.0, 508.05, places=2)

        # 5-phase staircase: C=1 -> C=2 -> C=4 -> C=8 -> C=16
        self.assertEqual([p[0] for p in frame.spark_phases], ["C=1", "C=2", "C=4", "C=8", "C=16"])
        self.assertEqual(len(frame.sparkline), 30)
        self.assertLess(frame.sparkline[0], frame.sparkline[-1])

        # Non-double-counted Decode Step identity: serial - actual == hidden
        self.assertTrue(frame.has_step_timers)
        self.assertAlmostEqual(
            frame.actual_ms,
            frame.l0_to_k_ms + frame.rtx_upper_ms + frame.exposed_wait_ms + frame.lm_dspark_ms,
            places=5,
        )
        self.assertAlmostEqual(frame.serial_ms - frame.actual_ms, frame.hidden_ms or 0.0, places=5)
        self.assertAlmostEqual(frame.speedup_x or 0.0, frame.serial_ms / frame.actual_ms, places=4)
        self.assertAlmostEqual(frame.rpc_gpu_ms + frame.rpc_worker_ms + frame.rpc_wire_ms, frame.rpc_rtt_ms, places=5)
        self.assertIn("7/7 exact parity", frame.caption)
        self.assertIn("C=16", frame.caption)

    # ---- Horizon layout -------------------------------------------------------------------------
    @staticmethod
    def _row(text: str, label: str) -> str:
        """Return the rendered line whose 8-column gutter label is `label` (ANSI stripped)."""
        for ln in mon.ANSI_RE.sub("", text).splitlines():
            if ln[2:10].strip() == label:
                return ln
        raise AssertionError(f"no row labelled {label!r}")

    def test_horizon_solid_plies_full_layout_and_color_modes(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        for w in (94, 96, 120):
            txt = mon.render_monitor_text(frame, width=w, color_mode="none")
            lines = txt.splitlines()
            self.assertEqual(len(lines), 22, f"width={w}")
            self.assertTrue(all(len(ln) <= w for ln in lines), [len(ln) for ln in lines])
            self.assertNotIn("\x1b[", txt)
        txt = mon.render_monitor_text(frame, width=94, color_mode="none")
        for token in ("tok/s", "31.8/req", "K=22", "L39", "LM", "DSpark 2.0/7", "wire", "25G+ TB5 NIC 0.95 Gb/s",
                      "RTT 1.74 ms", "EP=2 TB5 RDMA", "bf16 · 0 fp8", "serial", "actual", "hidden", "guards",
                      "reserve 0 overflows", "2× RTX PRO 6000 + 2× M5 Ultra", "16/16 · 0 waiting"):
            self.assertIn(token, txt)
        # The locked 3-row block digits spell the live tok/s and sit pinned to the right edge
        big = mon._big_rows("508.1")
        txt_lines = txt.splitlines()
        for r in range(3):
            row_glyph = big[r].rstrip()
            self.assertIn(row_glyph, txt_lines[2 + r])
            self.assertEqual(txt_lines[2 + r].index(row_glyph), 94 - 1 - len(big[0]))
        # No card chrome, no Braille textures, no meters: one borderless figure
        for ch in "╭╮╰╯│⣶⢖⠉⠛⠿⣿▓▒░":
            self.assertNotIn(ch, txt)
        # Every number is drawn once, next to the thing it measures
        for once in ("1.53×", "60.4 ms", "92.3 ms", "31.9 ms", "0.95 Gb/s", "1.74 ms"):
            self.assertEqual(txt.count(once), 1, once)

        # Solid plies: rank 0 hugs the bottom of its row (▄ / ▁), rank 1 the top (▀ / ▔), so each pair fuses
        gpu0, gpu1 = self._row(txt, "GPU0"), self._row(txt, "GPU1")
        self.assertIn("▄" * 22 + "▁" * 18 + " ▄▄ ", gpu0)
        self.assertIn("▀" * 22 + "▔" * 18 + " ▀▀ ", gpu1)
        self.assertIn("93.3 / 95.6 G", gpu0)
        # Metal starts exactly where the full CUDA layers stop (1 column = 1 layer)
        self.assertEqual(self._row(txt, "Mac0").index("▖"), gpu0.index("▁"))

        # Color: rank shades come from the dedicated rank tokens; the background is never painted
        txt_tc = mon.render_monitor_text(frame, width=94, color_mode="truecolor")
        txt_256 = mon.render_monitor_text(frame, width=94, color_mode="256")
        txt_16 = mon.render_monitor_text(frame, width=94, color_mode="16")
        txt_light = mon.render_monitor_text(frame, width=94, color_mode="truecolor", theme="light")
        self.assertIn("38;5;", txt_256)
        for t in (txt_tc, txt_256, txt_16, txt_light):
            self.assertNotIn("48;", t)
            # Same cells in every mode; only the NO_COLOR textures differ (Metal stripes, thin empty draft slots)
            expect = (
                txt.replace(" ▄▄ ▄▄▁▁▁▁▁", " ▄▄ ▄▄▄▄▄▄▄")
                .replace(" ▀▀ ▀▀▔▔▔▔▔", " ▀▀ ▀▀▀▀▀▀▀")
                .replace("▖", "▄")
                .replace("▘", "▀")
            )
            self.assertEqual(mon.ANSI_RE.sub("", t), expect)
        for name in ("CUDA_0", "CUDA_1", "CUDA_1_INK", "METAL_0", "METAL_1", "METAL_1_INK", "CYAN"):
            r, g, b = pal.TUI_DARK_TOKENS[name].rgb
            self.assertIn(f"38;2;{r};{g};{b}", txt_tc, name)
            r, g, b = pal.TUI_LIGHT_TOKENS[name].rgb
            self.assertIn(f"38;2;{r};{g};{b}", txt_light, name)
        # The retired magenta / lavender ramps no longer appear in the TUI
        for name in ("MAG_4", "VIOLET_2_T", "WIRE_T"):
            r, g, b = pal.TUI_DARK_TOKENS[name].rgb
            self.assertNotIn(f"38;2;{r};{g};{b}", txt_tc, name)

        # Inline '?' help replaces the footer hint without adding a row
        txt_help = mon.render_monitor_text(frame, width=94, color_mode="none", show_help=True)
        self.assertEqual(len(txt_help.splitlines()), 22)
        self.assertIn("Keys:", txt_help)

    def test_no_color_stripes_rows_fallback_and_dspark_slots(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        mono = mon.render_monitor_text(frame, width=94, color_mode="none")
        color = mon.ANSI_RE.sub("", mon.render_monitor_text(frame, width=94, color_mode="truecolor"))
        # NO_COLOR: Metal switches to stripes so it can never merge with the solid CUDA plies
        self.assertIn("▖" * 18, self._row(mono, "Mac0"))
        self.assertIn("▘" * 18, self._row(mono, "Mac1"))
        self.assertNotIn("▄", self._row(mono, "Mac0"))
        mono_lines = mono.splitlines()
        actual_idx = next(i for i, ln in enumerate(mono_lines) if ln.lstrip().startswith("actual"))
        step_metal = mono_lines[actual_idx + 1]
        self.assertIn("▘" * 24, step_metal)
        self.assertIn("▄", self._row(mono, "actual"))
        # With color available the texture is not needed: Metal stays solid
        self.assertNotIn("▖", self._row(color, "Mac0"))
        self.assertNotIn("▘", self._row(color, "Mac1"))
        self.assertIn("▄" * 18, self._row(color, "Mac0"))
        self.assertIn("▀" * 18, self._row(color, "Mac1"))

        # --ply-mode rows: every rank is its own 3/4-height bar (nothing relies on rows fusing)
        rows = mon.render_monitor_text(frame, width=94, color_mode="none", ply_mode="rows")
        self.assertEqual(len(rows.splitlines()), 22)
        for lbl in ("GPU0", "GPU1"):
            self.assertIn("▆" * 22 + "▂" * 18 + " ▆▆ ", self._row(rows, lbl))
        for lbl in ("Mac0", "Mac1"):
            self.assertIn("▆" * 18, self._row(rows, lbl))
        for lbl in ("GPU0", "GPU1", "Mac0", "Mac1", "serial", "actual"):
            for ch in "▄▀▁▔▖▘":
                self.assertNotIn(ch, self._row(rows, lbl), f"{lbl} {ch}")
        self.assertEqual(mon.render_monitor_text(frame, width=94, color_mode="none", ply_mode="bogus"), mono)

        # DSpark: 7 draft slots after the LM head, filled to the mean accepted depth at half-cell resolution
        self.assertIn(" ▄▄ ▄▄▁▁▁▁▁", self._row(mono, "GPU0"))
        frame.dspark_avg_accepted = 2.6
        mono_half = mon.render_monitor_text(frame, width=94, color_mode="none")
        self.assertIn("DSpark 2.6/7", mono_half)
        self.assertIn(" ▄▄ ▄▄▖▁▁▁▁", self._row(mono_half, "GPU0"))
        self.assertIn(" ▀▀ ▀▀▘▔▔▔▔", self._row(mono_half, "GPU1"))
        # In color, empty slots are a neutral track (same glyph, TRACK token), never a thin green line
        tc_half = mon.render_monitor_text(frame, width=94, color_mode="truecolor")
        tr, tg, tb = pal.TUI_DARK_TOKENS["TRACK"].rgb
        self.assertIn(f"\x1b[38;2;{tr};{tg};{tb}m▄▄▄▄\x1b[0m", tc_half)
        self.assertIn(" ▄▄ ▄▄▖▄▄▄▄", self._row(tc_half, "GPU0"))
        # A drafter that never ran shows its name and an empty track, not a fabricated acceptance
        frame.dspark_avg_accepted = None
        mono_off = mon.render_monitor_text(frame, width=94, color_mode="none")
        self.assertIn("DSpark-7", mono_off)
        self.assertNotIn("/7", mono_off.splitlines()[6])
        self.assertIn(" ▄▄ ▁▁▁▁▁▁▁", self._row(mono_off, "GPU0"))

    def test_axis_labels_layer_scaling_and_unmonitored_rank(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        axis94 = mon.render_monitor_text(frame, width=94, color_mode="none").splitlines()[6]
        self.assertEqual(axis94.split(), ["L0", "full", "K=22", "attention", "L39", "LM", "DSpark", "2.0/7"])
        # Tight panes drop the `full` / `attention` hints before they ever collide; K is never dropped
        txt72 = mon.render_monitor_text(frame, width=72, color_mode="none")
        axis72 = [ln for ln in txt72.splitlines() if "K=22" in ln][0]
        self.assertNotIn("attention", axis72)
        self.assertIn("1 column = 2 layers", axis72)
        self.assertIn("▄" * 11 + "▁" * 9 + " ▄▄ ", self._row(txt72, "GPU0"))
        self.assertTrue(all(len(ln) <= 72 for ln in txt72.splitlines()))
        # The bf16 guard moves to the guards row when the wire rule runs out of room; it is never lost
        self.assertNotIn("bf16", self._row(txt72, "wire"))
        self.assertIn("wire bf16 · 0 fp8", self._row(txt72, "guards"))

        # > 64 layers: 2 layers per column, labelled on the axis, with a half cell for an odd split
        f78 = mon.frame_from_receipt(HERO_RECEIPT)
        f78.total_layers, f78.local_layers = 78, 28
        t78 = mon.render_monitor_text(f78, width=94, color_mode="none")
        self.assertIn("1 column = 2 layers", t78)
        self.assertIn("K=28", t78)
        self.assertIn("L77", t78)
        self.assertIn("▄" * 14 + "▁" * 25 + " ▄▄ ", self._row(t78, "GPU0"))
        self.assertIn("▖" * 25, self._row(t78, "Mac0"))
        self.assertEqual(self._row(t78, "Mac0").index("▖"), self._row(t78, "GPU0").index("▁"))
        self.assertTrue(all(len(ln) <= 94 for ln in t78.splitlines()))
        f78.local_layers = 27
        t77 = mon.render_monitor_text(f78, width=94, color_mode="none")
        self.assertIn("▄" * 13 + "▖" + "▁" * 25, self._row(t77, "GPU0"))
        self.assertIn("▗" + "▖" * 25, self._row(t77, "Mac0"))
        # Exactly 64 layers without a drafter still fits 1 column per layer at width=94; 65 does not
        f64 = mon.frame_from_receipt(HERO_RECEIPT)
        f64.drafter, f64.dspark_target_k, f64.dspark_avg_accepted = None, None, None
        f64.total_layers, f64.local_layers = 64, 20
        t64 = mon.render_monitor_text(f64, width=94, color_mode="none")
        self.assertNotIn("1 column =", t64)
        self.assertIn("▄" * 20 + "▁" * 44 + " ▄▄", self._row(t64, "GPU0"))
        self.assertNotIn("DSpark", t64)
        f64.total_layers = 65
        self.assertIn("1 column = 2 layers", mon.render_monitor_text(f64, width=94, color_mode="none"))
        # 40 layers at full width stay 1 column per layer
        self.assertNotIn("1 column =", mon.render_monitor_text(frame, width=94, color_mode="none"))
        # K = 0 (everything remote) and an unknown split both render without inventing a band
        f0 = mon.frame_from_receipt(HERO_RECEIPT)
        f0.local_layers = 0
        t0 = mon.render_monitor_text(f0, width=94, color_mode="none")
        self.assertIn("K=0", t0)
        self.assertNotIn("L0–-1", t0)
        self.assertIn("L0–39 MoE + wire", t0)
        self.assertIn("▁" * 40, self._row(t0, "GPU0"))
        self.assertIn("▖" * 40, self._row(t0, "Mac0"))
        f0.local_layers = None
        t_unk = mon.render_monitor_text(f0, width=94, color_mode="none")
        self.assertIn("layer split unknown", t_unk)
        self.assertNotIn("▁", self._row(t_unk, "GPU0"))
        self.assertIn("93.3 / 95.6 G", self._row(t_unk, "GPU0"))

        # Mac1 unmonitored: dotted outline instead of a ply, no memory claim, and `R1 ✗` in the footer
        fu = mon.frame_from_receipt(HERO_RECEIPT)
        fu.residency = [r for r in fu.residency if r.label != "Mac R1"] + [
            mon.ResidencyRow(label="Mac R1", kind="metal_r1", status="unmonitored", note="unmonitored")
        ]
        fu.sources = [mon.SourceStatus("stats", True, "2Hz"), mon.SourceStatus("api", True), mon.SourceStatus("r0", True), mon.SourceStatus("r1", False)]
        tu = mon.render_monitor_text(fu, width=94, color_mode="none")
        mac1 = self._row(tu, "Mac1")
        self.assertIn("┄" * 18, mac1)
        self.assertIn("unmonitored", mac1)
        self.assertNotIn("▘", mac1)
        self.assertNotIn("%", mac1)
        self.assertIn("▖" * 18, self._row(tu, "Mac0"))
        self.assertIn("R0 ✓ · R1 ✗", tu)
        tu_tc = mon.render_monitor_text(fu, width=94, color_mode="truecolor")
        fr, fg, fb = pal.TUI_DARK_TOKENS["FAULT"].rgb
        self.assertIn(f"38;2;{fr};{fg};{fb}m✗", tu_tc)

    def test_short_panes_queue_count_and_transport_honesty(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        # 20 rows: the hypothetical serial pair goes first; the dimension line still carries the hidden time
        t20 = mon.render_monitor_text(frame, width=94, height=20, color_mode="none")
        self.assertEqual(len(t20.splitlines()), 20)
        self.assertNotIn("serial", t20)
        self.assertIn("60.4 ms", self._row(t20, "actual"))
        self.assertIn("wait", self._row(t20, "step"))
        self.assertIn("1.53×", t20)
        # Then spacer rows, never the guards or the footer
        for h in (19, 18, 17, 16):
            th = mon.render_monitor_text(frame, width=94, height=h, color_mode="none")
            self.assertLessEqual(len(th.splitlines()), h)
            for token in ("GPU0", "Mac1", "actual", "guards", "q quit"):
                self.assertIn(token, th, f"h={h}")
        self.assertEqual(len(mon.render_monitor_text(frame, width=80, height=20, color_mode="none").splitlines()), 20)

        # The queue count stays visible on every pane, including >= 92x16
        frame.waiting_slots = 4
        for w, h in ((120, 30), (96, 24), (96, 16), (92, 16), (80, 20), (72, 16)):
            tq = mon.render_monitor_text(frame, width=w, height=h, color_mode="none")
            self.assertTrue(all(len(ln) <= w for ln in tq.splitlines()), (w, h))
            self.assertLessEqual(len(tq.splitlines()), h)
            self.assertIn("16/16 · 4 waiting", tq.splitlines()[0], (w, h))
        tq_tc = mon.render_monitor_text(frame, width=96, height=16, color_mode="truecolor")
        wr, wg, wb = pal.TUI_DARK_TOKENS["WARN"].rgb
        self.assertIn(f"\x1b[1;38;2;{wr};{wg};{wb}m· 4 waiting", tq_tc)

        # 2.5GbE receipts (tcp_2_5gbe / tcp_2.5gbe / tcp_2p5gbe) never fall through to 10GbE
        seen = 0
        for name in (
            "qwen4_35b_fp8_sim5090_m4pro48.json",
            "qwen4_35b_fp8_sim5090_m5max128.json",
            "workstation_2spark_256g_deepseek_v41_flash_v2.json",
            "workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json",
            "workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json",
        ):
            rec = REPO_ROOT / "benchmarks" / "receipts" / name
            if not rec.is_file():
                continue
            seen += 1
            f25 = mon.frame_from_receipt(rec)
            self.assertEqual(f25.link_cap_gbps, 2.5, name)
            for w in (94, 80, 72):
                wire = self._row(mon.render_monitor_text(f25, width=w, color_mode="none"), "wire")
                self.assertIn("2.5GbE", wire, name)
                self.assertNotIn("10GbE", wire, name)
            self.assertNotIn("GbE", mon.render_monitor_svg(f25).replace("2.5GbE", ""), name)
        self.assertGreaterEqual(seen, 1)
        # All three spellings found in receipts resolve to 2.5GbE (and a bare 10GbE link stays 10GbE)
        base_rec = mon.unpack_receipt(json.loads(HERO_RECEIPT.read_text(encoding="utf-8")))
        with tempfile.TemporaryDirectory() as td:
            for tr, cap, lbl in (("tcp_2_5gbe", 2.5, "2.5GbE"), ("tcp_2.5gbe", 2.5, "2.5GbE"), ("tcp_2p5gbe", 2.5, "2.5GbE"), ("tcp_10gbe", 10.0, "10GbE")):
                rec = json.loads(json.dumps(base_rec))
                rec["topology"]["links"] = [{"transport": tr, "link_gbps": cap}]
                rp = Path(td) / "link.json"
                rp.write_text(json.dumps(rec), encoding="utf-8")
                f_l = mon.frame_from_receipt(rp)
                self.assertEqual(f_l.link_cap_gbps, cap, tr)
                self.assertEqual(f_l.ep_transport_label, "", tr)
                wire = self._row(mon.render_monitor_text(f_l, width=94, color_mode="none"), "wire")
                self.assertIn(f"── {lbl} ", wire, tr)
                self.assertIn("EP=2 ──", wire, tr)
                self.assertNotIn("TB5", wire, tr)
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", swap_probe_fn=lambda: None)
        for topo, cap, expect_lbl in (
            ("tcp_2_5gbe", 2.5, "2.5GbE"),
            ("tcp_2.5gbe", 2.5, "2.5GbE"),
            ("tcp_2p5gbe", 2.5, "2.5GbE"),
            ("tcp_10gbe", 10.0, "10GbE"),
            ("single_10gbe", None, "link"),
            ("dual_10gbe_striped", None, "Dual striped"),
        ):
            f_live = eng.ingest(now_mono=1.0, stats={"stats_schema": 1, "local_layers": 20, "link_topology": topo}, stats_ok=True,
                                health=None, api_ok=False, metrics=None, workers={}, once_mode=True)
            self.assertEqual(f_live.link_cap_gbps, cap, topo)
            wire_live = self._row(mon.render_monitor_text(f_live, width=94, color_mode="none"), "wire")
            self.assertIn(f"── {expect_lbl}", wire_live, topo)
            if cap is None:
                self.assertNotIn("10GbE", wire_live, topo)
        f_off_wire = eng.ingest(now_mono=2.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, once_mode=True)
        wire_off = self._row(mon.render_monitor_text(f_off_wire, width=94, color_mode="none"), "wire")
        self.assertIn("── offline ", wire_off)
        self.assertNotIn("10GbE", wire_off)
        self.assertNotIn("link", wire_off)

        # Never fabricate TB5/RDMA: TB5-TCP, Dual-10GbE and EP=1 receipts say only what the topology reported
        tb5_tcp_rec = REPO_ROOT / "benchmarks" / "receipts" / "workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json"
        if tb5_tcp_rec.is_file():
            t_tcp = mon.render_monitor_text(mon.frame_from_receipt(tb5_tcp_rec), width=96, color_mode="none")
            self.assertIn("EP=2 TB5 TCP", t_tcp)
            self.assertNotIn("RDMA", t_tcp)
        dual10g_rec = REPO_ROOT / "benchmarks" / "receipts" / "workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json"
        if dual10g_rec.is_file():
            t_d10 = mon.render_monitor_text(mon.frame_from_receipt(dual10g_rec), width=96, color_mode="none")
            self.assertIn("Dual 10GbE", t_d10)
            self.assertIn("EP=2", t_d10)
            self.assertNotIn("TB5", t_d10)
            self.assertNotIn("RDMA", t_d10)
        ep1_rec = REPO_ROOT / "benchmarks" / "receipts" / "workstation_deepseek_v41_flash_1mac_dspark7.json"
        if ep1_rec.is_file():
            f_ep1 = mon.frame_from_receipt(ep1_rec)
            f_ep1.ep_transport_label = "TB5 RDMA"  # even a stray label must not surface when EP=1
            t_ep1 = mon.render_monitor_text(f_ep1, width=96, color_mode="none")
            for banned in ("TB5", "RDMA", "EP=", "Mac1"):
                self.assertNotIn(banned, t_ep1)
            self.assertEqual(len(t_ep1.splitlines()), 21)

    def test_theme_detection_idle_prefill_and_stale_step(self) -> None:
        tty_yes = _FakeTTY(True)
        self.assertEqual(pal.detect_theme(tty_yes, {"COLORFGBG": "0;15"}, probe_osc11=False), "light")
        self.assertEqual(pal.detect_theme(tty_yes, {"COLORFGBG": "15;0"}, probe_osc11=False), "dark")
        self.assertEqual(pal.detect_theme(tty_yes, {}, requested="light", probe_osc11=False), "light")
        self.assertEqual(pal.detect_theme(tty_yes, {}, requested="auto", probe_osc11=False), "dark")
        # Live OSC 11 background RGB must beat stale/misleading COLORFGBG (e.g. iTerm2 dark theme)
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"COLORFGBG": "0;15"}, clear=False):
            with mock.patch.object(pal, "_probe_osc11_light", return_value=False):
                self.assertEqual(pal.detect_theme(tty_yes, requested="auto", probe_osc11=True), "dark")
            with mock.patch.object(pal, "_probe_osc11_light", return_value=None):
                self.assertEqual(pal.detect_theme(tty_yes, requested="auto", probe_osc11=True), "light")

        # MIXED: decode stays the hero; prefill load is a cyan aside
        f = mon.frame_from_receipt(HERO_RECEIPT)
        f.prefill_busy_pct = 55.0
        f.prefill_tok_s = 7800.0
        f.activity_badge = "MIXED"
        rendered = mon.render_monitor_text(f, width=96, color_mode="none")
        self.assertIn("● MIXED", rendered)
        self.assertIn("prefill 55% busy · 7.8k tok/s", rendered)
        self.assertIn(mon._big_rows("508.1")[0].rstrip(), rendered)
        # PREFILL: the hero switches to the prefill rate, in cyan
        f.activity_badge = "PREFILL"
        f.tok_s = 0.0
        f.prefill_busy_pct = 96.0
        f.step_stale = True
        pre = mon.render_monitor_text(f, width=96, color_mode="truecolor")
        pre_plain = mon.ANSI_RE.sub("", pre)
        self.assertIn("● PREFILL", pre_plain)
        self.assertIn("prefill tok/s", pre_plain)
        self.assertIn("96% busy", pre_plain)
        self.assertIn(mon._big_rows("7800")[0], pre_plain)
        cr, cg, cb = pal.TUI_DARK_TOKENS["CYAN"].rgb
        self.assertIn(f"\x1b[1;38;2;{cr};{cg};{cb}m" + mon._big_rows("7800")[0], pre)
        self.assertEqual(self._row(pre_plain, "last")[:6], "  last")

        # Swap probe is throttled to >= 1 Hz inside the 2 Hz MonitorEngine
        swap_calls = {"n": 0}

        def _swap_probe() -> float:
            swap_calls["n"] += 1
            return 0.0

        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", poll_interval_s=0.5, swap_probe_fn=_swap_probe, local_is_rig_mac=True)
        for t in (10.0, 10.5, 11.0, 11.5):
            f_sw = eng.ingest(now_mono=t, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={})
        self.assertEqual(swap_calls["n"], 2)
        self.assertIn("local Mac swap 0.00 MB", mon.render_monitor_text(f_sw, width=96, color_mode="none"))

        # IDLE: placement stays lit (the weights are still resident); everything time-based dims as one
        f_idle = mon.frame_from_receipt(HERO_RECEIPT)
        f_idle.state = "IDLE"
        f_idle.idle_seconds = 5.0
        f_idle.tok_s = 0.0
        t_idle_tc = mon.render_monitor_text(f_idle, width=96, color_mode="truecolor")
        t_idle_plain = mon.ANSI_RE.sub("", t_idle_tc)
        self.assertIn("○ IDLE 5s", t_idle_plain)
        self.assertIn("idle 5s", t_idle_plain)
        self.assertIn(mon._big_rows("0.0")[0], t_idle_plain)
        self.assertIn("25G+ TB5 NIC idle", self._row(t_idle_plain, "wire"))
        self.assertNotIn("Gb/s", t_idle_plain)
        self.assertIn("DSpark-7", t_idle_plain)
        c0 = "38;2;" + ";".join(map(str, pal.TUI_DARK_TOKENS["CUDA_0"].rgb))
        m0 = "38;2;" + ";".join(map(str, pal.TUI_DARK_TOKENS["METAL_0"].rgb))
        i1 = "38;2;" + ";".join(map(str, pal.TUI_DARK_TOKENS["INK1"].rgb))
        i2 = "38;2;" + ";".join(map(str, pal.TUI_DARK_TOKENS["INK2"].rgb))
        i3 = "38;2;" + ";".join(map(str, pal.TUI_DARK_TOKENS["INK3"].rgb))
        idle_lines = t_idle_tc.splitlines()
        gpu0_idle = [ln for ln in idle_lines if "GPU0" in ln][0]
        self.assertIn(f"\x1b[{c0}m▄", gpu0_idle)
        self.assertNotIn("\x1b[2;", gpu0_idle)
        actual_idle = [ln for ln in idle_lines if "actual" in ln][0]
        metal_idle = idle_lines[idle_lines.index(actual_idle) + 1]
        # ... including the hidden-time dimension line, its value, and the Metal ply (no bright leftovers)
        self.assertIn(f"\x1b[2;{c0}m▄", actual_idle)
        self.assertIn(f"\x1b[2;{i3}m├", actual_idle)
        self.assertIn(f"\x1b[2;{i2}m31.9 ms", actual_idle)
        self.assertIn(f"\x1b[2;{m0}m▀", metal_idle)
        for ln in (actual_idle, metal_idle):
            self.assertNotIn(f"\x1b[{c0}m", ln)
            self.assertNotIn(f"\x1b[{m0}m", ln)
            self.assertNotIn(i1, ln)
        active_tc = mon.render_monitor_text(mon.frame_from_receipt(HERO_RECEIPT), width=96, color_mode="truecolor")
        self.assertIn(f"\x1b[1;{i1}m31.9 ms", active_tc)
        self.assertIn(f"\x1b[{m0}m▀", active_tc)

        # Engine: an idle tick zeroes tok/s AND a stale /health prefill rate; zero us_prefill_* delta stays IDLE
        eng2 = mon.MonitorEngine(model_slug="deepseek-v41-flash", swap_probe_fn=lambda: None)
        base_st = {"stats_schema": 1, "local_layers": 20, "max_slots": 16, "window_calls": 10, "us_prefill_lower": 100}
        stale_health = {"live": {"connections": 0, "waiting": 0, "decode_tokens_per_second": 0.0, "prefill_tokens_per_second": 5000.0}}
        eng2.ingest(now_mono=1.0, stats=base_st, stats_ok=True, health=stale_health, api_ok=True, metrics=None, workers={})
        f2 = eng2.ingest(now_mono=2.0, stats=base_st, stats_ok=True, health=stale_health, api_ok=True, metrics=None, workers={})
        self.assertEqual(f2.state, "IDLE")
        self.assertEqual(f2.prefill_busy_pct, 0.0)
        self.assertEqual(f2.prefill_tok_s, 0.0)
        self.assertEqual(f2.tok_s, 0.0)
        t2 = mon.render_monitor_text(f2, width=96, color_mode="none")
        self.assertNotIn("prefill", t2)
        self.assertNotIn("5.0k", t2)

        # Engine: a pure-prefill tick holds the last decode step, flagged stale (never presented as live)
        eng3 = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=1, swap_probe_fn=lambda: None)
        dec = {
            "stats_schema": 1, "local_layers": 20, "max_slots": 16, "prefill_calls": 1,
            "window_calls": 100, "window_rows": 1000, "pingpong_calls": 100,
            "us_l0_to_k": 1_000_000, "us_rtx_upper_only": 500_000, "us_upper_total": 2_000_000,
            "us_mac_gpu": 2_000_000, "us_mac_wall": 2_500_000, "us_wire_rtt": 3_000_000,
            "us_lm_head": 100_000, "us_dspark": 200_000, "us_overlap_saved": 1_000_000,
            "us_prefill_lower": 0, "us_prefill_upper_rtx": 0, "us_prefill_mac_rpc": 0,
        }
        decoding = {"live": {"decode_tokens_per_second": 100.0, "prefill_tokens_per_second": 0.0}, "connections": 1, "waiting": 0}
        eng3.ingest(now_mono=1.0, stats=dec, stats_ok=True, health=decoding, api_ok=True, metrics=None, workers={})
        dec2 = dict(dec, window_calls=110, window_rows=1100, pingpong_calls=110, us_l0_to_k=1_100_000, us_rtx_upper_only=550_000,
                    us_upper_total=2_200_000, us_mac_gpu=2_200_000, us_mac_wall=2_750_000, us_wire_rtt=3_300_000,
                    us_lm_head=110_000, us_dspark=220_000, us_overlap_saved=1_100_000)
        f_dec = eng3.ingest(now_mono=2.0, stats=dec2, stats_ok=True, health=decoding, api_ok=True, metrics=None, workers={})
        self.assertTrue(f_dec.has_step_timers)
        self.assertFalse(f_dec.step_stale)
        pre_st = dict(dec2, us_prefill_lower=600_000, us_prefill_upper_rtx=200_000)
        prefilling = {"live": {"decode_tokens_per_second": 0.0, "prefill_tokens_per_second": 4218.0}, "connections": 1, "waiting": 0}
        f_pre = eng3.ingest(now_mono=3.0, stats=pre_st, stats_ok=True, health=prefilling, api_ok=True, metrics=None, workers={})
        self.assertEqual((f_pre.state, f_pre.activity_badge), ("ACTIVE", "PREFILL"))
        self.assertTrue(f_pre.step_stale)
        self.assertTrue(f_pre.has_step_timers)
        self.assertAlmostEqual(f_pre.actual_ms, f_dec.actual_ms, places=4)
        t_pre = mon.render_monitor_text(f_pre, width=96, color_mode="none")
        self.assertIn(mon._big_rows("4218")[0], t_pre)
        self.assertEqual(self._row(t_pre, "last")[:6], "  last")

        # The SVG never invents a speedup or a hidden time it was not given
        f_miss = mon.MonitorFrame(mode="live", model="custom", state="ACTIVE", has_step_timers=True, serial_ms=50.0, actual_ms=40.0, speedup_x=None, avg_rows=None)
        svg_miss = mon.render_monitor_svg(f_miss)
        self.assertNotIn("×", svg_miss)
        self.assertNotIn("hidden", svg_miss)
        self.assertIn("unmeasured", svg_miss)

    def test_cli_replay_once_json_and_svg_determinism(self) -> None:
        buf_once = io.StringIO()
        with redirect_stdout(buf_once):
            rc1 = cli_main(["monitor", "--replay", str(HERO_RECEIPT), "--once", "--width", "96", "--color", "none"])
        self.assertEqual(rc1, 0)
        once = buf_once.getvalue()
        self.assertIn("TB5 RDMA", once)
        self.assertIn("▄" * 22 + "▁" * 18, once)

        # Fallback flag for terminals with line spacing: both spellings select separate rows
        for flags in (["--separate-rows"], ["--ply-mode", "rows"]):
            buf_rows = io.StringIO()
            with redirect_stdout(buf_rows):
                rc_rows = cli_main(["monitor", "--replay", str(HERO_RECEIPT), "--once", "--width", "96", "--color", "none", *flags])
            self.assertEqual(rc_rows, 0)
            self.assertIn("▆" * 22 + "▂" * 18, buf_rows.getvalue())
            self.assertNotIn("▁", buf_rows.getvalue())
        buf_h = io.StringIO()
        with redirect_stdout(buf_h):
            cli_main(["monitor", "--replay", str(HERO_RECEIPT), "--once", "--width", "94", "--height", "20", "--color", "none"])
        self.assertEqual(len(buf_h.getvalue().rstrip("\n").splitlines()), 20)

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc2 = cli_main(["monitor", "--replay", str(HERO_RECEIPT), "--json"])
        self.assertEqual(rc2, 0)
        data = json.loads(buf_json.getvalue())
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "replay")
        self.assertAlmostEqual(data["tok_s"], 508.05, places=2)
        self.assertIs(data["step_stale"], False)

        with tempfile.TemporaryDirectory() as td:
            svg1_p = Path(td) / "hero1.svg"
            svg2_p = Path(td) / "hero2.svg"
            with redirect_stdout(io.StringIO()):
                rc3 = cli_main(["monitor", "--replay", str(HERO_RECEIPT), "--render-svg", str(svg1_p)])
                rc4 = cli_main(["monitor", "--replay", str(HERO_RECEIPT), "--render-svg", str(svg2_p), "--separate-rows", "--theme", "light"])
            self.assertEqual((rc3, rc4), (0, 0))
            svg1 = svg1_p.read_text(encoding="utf-8")
            svg2 = svg2_p.read_text(encoding="utf-8")
            self.assertEqual(svg1, svg2, "SVG hero must be byte-deterministic (and independent of TUI-only flags)")
            self.assertLess(len(svg1.encode("utf-8")), 20 * 1024)
            root = ET.fromstring(svg1)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("<image", svg1)
            self.assertNotIn("data:", svg1)
            self.assertIn("7/7 exact parity", svg1)
            for name in ("CUDA_0", "CUDA_1", "CUDA_1_INK", "METAL_0", "METAL_1", "METAL_1_INK", "CYAN", "CYAN_FILL", "TRACK"):
                self.assertIn(pal.TUI_DARK_TOKENS[name].hex, svg1, name)
            for name in ("MAG_4", "VIOLET_2_T", "WIRE_T"):
                self.assertNotIn(pal.TUI_DARK_TOKENS[name].hex, svg1, name)
            texts = [el.text for el in root.iter() if el.tag.endswith("text") and el.text]
            for needle in ("tok/s", "K=22", "DSpark", "2.0/7", "TB5 RDMA", "31.9 ms", "60.4 ms", "1.53×", "GPU0", "Mac1"):
                self.assertTrue(any(needle in t for t in texts), needle)
            # Block / rule glyphs are drawn as vector paths, never as <text> (prevents cross-OS font drift)
            for t in texts:
                for ch in set("█▓▒░▚│") | mon.SVG_DRAWN_GLYPHS:
                    self.assertNotIn(ch, t)
            self.assertGreaterEqual(sum(1 for el in root.iter() if el.tag.endswith("path")), 20)

            committed_hero = REPO_ROOT / "docs" / "assets" / "monitor-hero.svg"
            if committed_hero.is_file():
                # Committed asset is regenerated in PR 3.0i (and publish_public.sh); verify it remains valid compact SVG.
                committed_svg = committed_hero.read_text(encoding="utf-8")
                ET.fromstring(committed_svg)
                self.assertLess(len(committed_svg.encode("utf-8")), 20 * 1024)
        # Every committed receipt renders to valid, compact, pure SVG
        for rec in sorted((REPO_ROOT / "benchmarks" / "receipts").glob("*.json")):
            try:
                f_any = mon.frame_from_receipt(rec)
            except HybridAFDError:
                continue
            svg_any = mon.render_monitor_svg(f_any)
            ET.fromstring(svg_any)
            self.assertLess(len(svg_any.encode("utf-8")), 20 * 1024, rec.name)


class TestMonitorDeltaEngineAndProtocols(unittest.TestCase):
    def test_negative_delta_reset_clamping_and_prometheus_fallback(self) -> None:
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: None)
        st1 = {
            "stats_schema": 1,
            "local_layers": 20,
            "max_slots": 16,
            "gpu_vram_used_bytes": [80 << 30, 80 << 30],
            "gpu_vram_total_bytes": [96 << 30, 96 << 30],
            "mac_metal_active_bytes": 68 << 30,
            "mac_metal_limit_bytes": 78 << 30,
            "host_rss_bytes": int(5.3 * (1 << 30)),
            "engram_bytes": 188 << 30,
            "window_calls": 100,
            "window_rows": 2000,
            "pingpong_calls": 100,
            "us_l0_to_k": 2_000_000,
            "us_rtx_upper_only": 1_000_000,
            "us_upper_total": 4_000_000,
            "us_mac_gpu": 5_000_000,
            "us_mac_wall": 6_000_000,
            "us_wire_rtt": 8_000_000,
            "us_lm_head": 200_000,
            "us_dspark": 500_000,
            "us_overlap_saved": 3_000_000,
            "wire_bytes_tx": 10_000_000,
            "wire_bytes_rx": 10_000_000,
            "fp8_wire_enabled": False,
            "fp8_wire_calls": 0,
            "mac_reserve_overflows": 0,
            "mac_max_mid_pass_growth": 0,
        }
        m1 = mon.parse_prometheus_metrics("tensorfold:generation_tokens_total 1000\ntensorfold:requests_running 4\n")
        eng.ingest(now_mono=10.0, stats=st1, stats_ok=True, health={}, api_ok=True, metrics=m1, workers={})

        # Normal delta tick
        st2 = dict(st1, window_calls=110, window_rows=2200, pingpong_calls=110,
                   us_l0_to_k=2_200_000, us_rtx_upper_only=1_100_000, us_upper_total=4_400_000,
                   us_mac_gpu=5_500_000, us_mac_wall=6_600_000, us_wire_rtt=8_800_000,
                   us_lm_head=220_000, us_dspark=550_000, us_overlap_saved=3_300_000,
                   wire_bytes_tx=12_000_000, wire_bytes_rx=12_000_000)
        m2 = mon.parse_prometheus_metrics("tensorfold:generation_tokens_total 1200\ntensorfold:requests_running 4\n")
        f2 = eng.ingest(now_mono=11.0, stats=st2, stats_ok=True, health={}, api_ok=True, metrics=m2, workers={})
        self.assertEqual(f2.state, "ACTIVE")
        self.assertAlmostEqual(f2.tok_s or 0.0, 200.0, places=1)
        # Without --worker, Mac R0 reads handshake snapshot
        mac_rows = [r for r in f2.residency if r.label == "Mac R0"]
        self.assertEqual(len(mac_rows), 1)
        self.assertEqual(mac_rows[0].status, "snapshot")
        self.assertEqual(mac_rows[0].note, "handshake snapshot")
        # Off-Mac swap is explicitly unmonitored
        swap_g = [g for g in f2.guards if g.label == "swap"][0]
        self.assertIn("unmonitored", swap_g.text)

        # Simulate /afd_reset_stats mid-run (counters drop to small values!)
        st_reset = dict(st1, window_calls=5, window_rows=100, pingpong_calls=5,
                        us_l0_to_k=100_000, us_rtx_upper_only=50_000, us_upper_total=200_000,
                        us_mac_gpu=250_000, us_mac_wall=300_000, us_wire_rtt=400_000,
                        us_lm_head=10_000, us_dspark=25_000, us_overlap_saved=150_000,
                        wire_bytes_tx=500_000, wire_bytes_rx=500_000)
        m_reset = mon.parse_prometheus_metrics("tensorfold:generation_tokens_total 50\ntensorfold:requests_running 2\n")
        f3 = eng.ingest(now_mono=12.0, stats=st_reset, stats_ok=True, health={}, api_ok=True, metrics=m_reset, workers={})
        self.assertGreaterEqual(f3.actual_ms, 0.0)
        self.assertGreaterEqual(f3.tok_s or 0.0, 0.0)
        self.assertGreaterEqual(f3.exposed_wait_ms, 0.0)

    def test_thin_schema_degrades_gracefully_without_us_timers(self) -> None:
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: None)
        thin_stats = {
            "ok": 1,
            "stats_schema": 1,
            "local_layers": 16,
            "avg_decode_wire_rtt_us": 2100.0,
            "avg_decode_mac_gpu_us": 1400.0,
        }
        f = eng.ingest(
            now_mono=1.0,
            stats=thin_stats,
            stats_ok=True,
            health={"live": {"decode_tokens_per_second": 48.5}, "connections": 2, "waiting": 0},
            api_ok=True,
            metrics=None,
            workers={},
            once_mode=True,
        )
        self.assertFalse(f.has_step_timers)
        self.assertTrue(f.has_rpc)
        self.assertAlmostEqual(f.rpc_rtt_ms, 2.1, places=2)
        rendered80 = mon.render_monitor_text(f, width=80, color_mode="none")
        # No step timers: one honest RTT line, never a fabricated step figure
        self.assertNotIn("serial", rendered80)
        self.assertNotIn("actual", rendered80)
        self.assertNotIn("hidden", rendered80)
        self.assertIn("2.10 ms  =  Metal GPU 1.40 + worker 0.00 + wire 0.70", rendered80)
        self.assertIn("RTT 2.10 ms", rendered80)
        self.assertIn("K=16", rendered80)
        self.assertTrue(all(len(ln) <= 80 for ln in rendered80.splitlines()))

    def test_worker_binary_protocol_mock_and_auth(self) -> None:
        expected_tok = "monitor-test-token"
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        wport = srv.getsockname()[1]
        stop_ev = threading.Event()

        def _serve() -> None:
            srv.settimeout(0.2)
            while not stop_ev.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(1.0)
                    try:
                        while True:
                            rh = mon._recv_exact(conn, mon.AFD_HDR_SZ)
                            magic, op, _fl, seq, plen = struct.unpack(mon.AFD_HDR_FMT, rh)
                            payload = mon._recv_exact(conn, plen) if plen else b""
                            if op == mon.AFD_OP_HELLO:
                                ok = 0 if payload.decode("utf-8") == expected_tok else 1
                                body = struct.pack(mon.HELLO_RESP_FMT, ok, mon.AFD_PROTO_VERSION)
                            elif op == mon.AFD_OP_MODEL_INFO:
                                body = struct.pack(mon.MODEL_INFO_FMT, 5120, 1536, 384, 6, 40, 0, mon.AFD_CAP_WORKER_INFO, mon.AFD_PROTO_VERSION)
                            elif op == mon.AFD_OP_WORKER_INFO:
                                body = json.dumps({"tuning_loaded": True, "ep_world": 2, "ep_rank": 0, "chip_slug": "apple_m5_ultra"}).encode("utf-8")
                            elif op == mon.AFD_OP_HEALTH:
                                body = struct.pack(
                                    mon.MAC_HEALTH_FMT,
                                    0, 20, 20, 2, 128, 2688, 1, 4242,
                                    int(67.9 * (1 << 30)), int(67.9 * (1 << 30)), int(78.0 * (1 << 30)),
                                    int(68.0 * (1 << 30)), int(68.0 * (1 << 30)), int(78.0 * (1 << 30)),
                                    1 << 30, 2 << 30, 500, 12000, 0, 0, 750_000, 900_000,
                                )
                            else:
                                break
                            conn.sendall(struct.pack(mon.AFD_HDR_FMT, magic, op, 0, seq, len(body)) + body)
                    except Exception:
                        pass

        th = threading.Thread(target=_serve, daemon=True)
        th.start()
        try:
            # Valid token succeeds and populates model_info, worker_info, and health
            client = mon.WorkerProbeClient("r0", "127.0.0.1", wport, token=expected_tok)
            try:
                h, err = client.poll()
                self.assertIsNone(err)
                self.assertIsNotNone(h)
                assert h is not None
                self.assertEqual(h["start_layer"], 20)
                self.assertEqual(h["reserve_overflows"], 0)
                self.assertTrue(client.worker_info.get("tuning_loaded"))
                self.assertEqual(client.worker_info.get("ep_world"), 2)
                self.assertEqual(client.model_info.get("quant"), "mxfp4")
            finally:
                client.close()

            # Wrong token is rejected
            bad_client = mon.WorkerProbeClient("r0", "127.0.0.1", wport, token="wrong-token")
            try:
                h2, err2 = bad_client.poll()
                self.assertIsNone(h2)
                self.assertIn("auth rejected", str(err2))
            finally:
                bad_client.close()
        finally:
            stop_ev.set()
            srv.close()
            th.join(timeout=1.0)

    def test_p1_regressions_slots_offline_guards_idle_once_unknown_layers_and_prefill(self) -> None:
        # P1-1: /health `connections` = running + waiting -> active_slots = max(0, connections - waiting)
        eng1 = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: None)
        f_slots = eng1.ingest(
            now_mono=1.0,
            stats={"ok": 1, "stats_schema": 1, "local_layers": 20, "max_slots": 16},
            stats_ok=True,
            health={"live": {"decode_tokens_per_second": 210.0}, "connections": 20, "waiting": 4},
            api_ok=True,
            metrics=None,
            workers={},
            once_mode=True,
        )
        self.assertEqual(f_slots.active_slots, 16)
        self.assertEqual(f_slots.waiting_slots, 4)

        # P1-2: Offline / no data must never claim healthy guards or "handshake snapshot"
        eng_off = mon.MonitorEngine(model_slug=None, window_s=3, swap_probe_fn=lambda: None)
        f_off = eng_off.ingest(
            now_mono=1.0,
            stats=None,
            stats_ok=False,
            health=None,
            api_ok=False,
            metrics=None,
            workers={},
            once_mode=True,
        )
        self.assertEqual(f_off.state, "OFFLINE")
        g_map = {g.label: g for g in f_off.guards}
        self.assertEqual(g_map["wire"].text, "unmonitored")
        self.assertEqual(g_map["reserve"].text, "unmonitored")
        self.assertEqual(f_off.residency[0].note, "unmonitored")

        # P1-3: --once on an idle coordinator with nonzero lifetime window_calls must report IDLE (not ACTIVE)
        eng_idle = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: None)
        f_idle = eng_idle.ingest(
            now_mono=1.0,
            stats={
                "ok": 1, "stats_schema": 1, "local_layers": 20, "max_slots": 16,
                "window_calls": 5000, "window_rows": 10000, "pingpong_calls": 5000,
                "us_l0_to_k": 5_000_000, "us_rtx_upper_only": 2_000_000, "us_upper_total": 8_000_000,
                "us_mac_gpu": 9_000_000, "us_mac_wall": 10_000_000, "us_wire_rtt": 12_000_000,
                "us_lm_head": 500_000, "us_dspark": 1_000_000, "us_overlap_saved": 4_000_000,
            },
            stats_ok=True,
            health={"live": {"decode_tokens_per_second": 0.0}, "connections": 0, "waiting": 0},
            api_ok=True,
            metrics=None,
            workers={},
            once_mode=True,
        )
        self.assertEqual(f_idle.state, "IDLE")

        # P1-4: Unknown total_layers (no --model, no --worker) must suppress fabricated RPC divisor
        eng_unk = mon.MonitorEngine(model_slug=None, window_s=3, swap_probe_fn=lambda: None)
        f_unk = eng_unk.ingest(
            now_mono=1.0,
            stats={
                "ok": 1, "stats_schema": 1, "local_layers": 10, "max_slots": 8,
                "window_calls": 100, "window_rows": 500, "pingpong_calls": 100,
                "us_l0_to_k": 1_000_000, "us_rtx_upper_only": 500_000, "us_upper_total": 2_000_000,
                "us_mac_gpu": 2_000_000, "us_mac_wall": 2_500_000, "us_wire_rtt": 3_000_000,
                "us_lm_head": 100_000, "us_dspark": 200_000, "us_overlap_saved": 1_000_000,
            },
            stats_ok=True,
            health={"live": {"decode_tokens_per_second": 90.0}, "connections": 1, "waiting": 0},
            api_ok=True,
            metrics=None,
            workers={},
            once_mode=True,
        )
        self.assertFalse(f_unk.has_rpc)
        self.assertIsNone(f_unk.avg_rpcs)

        # P1-6: Mid-prefill bump & unwind in us_mac_wall/us_wire_rtt must NOT trip reset or pollute hidden/speedup
        eng_pf = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=1, swap_probe_fn=lambda: None)
        base_st = {
            "ok": 1, "stats_schema": 1, "local_layers": 20, "max_slots": 16,
            "prefill_calls": 1, "window_calls": 100, "window_rows": 1000, "pingpong_calls": 100,
            "us_l0_to_k": 1_000_000, "us_rtx_upper_only": 500_000, "us_upper_total": 2_000_000,
            "us_mac_gpu": 2_000_000, "us_mac_wall": 2_500_000, "us_wire_rtt": 3_000_000,
            "us_lm_head": 100_000, "us_dspark": 200_000, "us_overlap_saved": 1_000_000,
            "wire_bytes_tx": 1_000_000, "wire_bytes_rx": 1_000_000,
        }
        eng_pf.ingest(now_mono=1.0, stats=base_st, stats_ok=True, health={"live": {"decode_tokens_per_second": 100.0}, "connections": 1, "waiting": 0}, api_ok=True, metrics=None, workers={})
        clean_st = dict(
            base_st, window_calls=110, window_rows=1100, pingpong_calls=110,
            us_l0_to_k=1_100_000, us_rtx_upper_only=550_000, us_upper_total=2_200_000,
            us_mac_gpu=2_200_000, us_mac_wall=2_750_000, us_wire_rtt=3_300_000,
            us_lm_head=110_000, us_dspark=220_000, us_overlap_saved=1_100_000,
            wire_bytes_tx=1_100_000, wire_bytes_rx=1_100_000,
        )
        f_clean = eng_pf.ingest(now_mono=2.0, stats=clean_st, stats_ok=True, health={"live": {"decode_tokens_per_second": 100.0}, "connections": 1, "waiting": 0}, api_ok=True, metrics=None, workers={})
        # Mid-prefill: prefill_calls bumps to 2 and us_mac_wall/us_wire_rtt temporarily spike
        pf_st = dict(
            clean_st, prefill_calls=2, window_calls=120, window_rows=1200, pingpong_calls=120,
            us_l0_to_k=1_200_000, us_rtx_upper_only=600_000, us_upper_total=2_400_000,
            us_mac_gpu=3_500_000, us_mac_wall=4_500_000, us_wire_rtt=5_500_000,
            us_lm_head=120_000, us_dspark=240_000, us_overlap_saved=2_400_000,
            wire_bytes_tx=1_200_000, wire_bytes_rx=1_200_000,
        )
        f_pf = eng_pf.ingest(now_mono=3.0, stats=pf_st, stats_ok=True, health={"live": {"decode_tokens_per_second": 100.0}, "connections": 1, "waiting": 0}, api_ok=True, metrics=None, workers={})
        self.assertAlmostEqual(f_pf.hidden_ms or 0.0, f_clean.hidden_ms or 0.0, places=4)
        self.assertAlmostEqual(f_pf.rpc_rtt_ms, f_clean.rpc_rtt_ms, places=4)
        # Unwind tick: us_mac_wall drops back down -> must NOT trigger false reset!
        self.assertFalse(mon._stats_reset_detected(pf_st, dict(pf_st, window_calls=130, us_mac_wall=3_000_000)))

    def test_sustained_prefill_churn_does_not_freeze_and_tracks_window(self) -> None:
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: None)
        health = {"live": {"decode_tokens_per_second": 100.0}, "connections": 2, "waiting": 0}
        st = {
            "ok": 1, "stats_schema": 1, "local_layers": 20, "max_slots": 16,
            "prefill_calls": 1, "window_calls": 100, "window_rows": 1000, "pingpong_calls": 100,
            "us_l0_to_k": 1_000_000, "us_rtx_upper_only": 500_000, "us_upper_total": 2_000_000,
            "us_mac_gpu": 200_000, "us_mac_wall": 250_000, "us_wire_rtt": 300_000,
            "us_lm_head": 100_000, "us_dspark": 200_000, "us_overlap_saved": 100_000,
            "wire_bytes_tx": 1_000_000, "wire_bytes_rx": 1_000_000,
        }
        # Tick 1 & 2: clean decode (25 ms/win mac_wall, 10 ms/win hidden)
        eng.ingest(now_mono=1.0, stats=dict(st), stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        st = dict(
            st, window_calls=110, window_rows=1100, pingpong_calls=110,
            us_l0_to_k=1_100_000, us_rtx_upper_only=550_000, us_upper_total=2_200_000,
            us_mac_gpu=400_000, us_mac_wall=500_000, us_wire_rtt=600_000,
            us_lm_head=110_000, us_dspark=220_000, us_overlap_saved=200_000,
        )
        f2 = eng.ingest(now_mono=2.0, stats=dict(st), stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        self.assertAlmostEqual(f2.hidden_ms or 0.0, 10.0, places=2)

        # Ticks 3..10: sustained 1 completed prefill/s with true hidden=80 ms/win, mac_wall=120 ms/win
        frames_phase1 = []
        for t in range(3, 11):
            st = dict(
                st,
                prefill_calls=st["prefill_calls"] + 1,
                window_calls=st["window_calls"] + 10,
                window_rows=st["window_rows"] + 100,
                pingpong_calls=st["pingpong_calls"] + 10,
                us_l0_to_k=st["us_l0_to_k"] + 100_000,
                us_rtx_upper_only=st["us_rtx_upper_only"] + 50_000,
                us_upper_total=st["us_upper_total"] + 200_000,
                us_mac_gpu=st["us_mac_gpu"] + 1_000_000,
                us_mac_wall=st["us_mac_wall"] + 1_200_000,
                us_wire_rtt=st["us_wire_rtt"] + 1_500_000,
                us_lm_head=st["us_lm_head"] + 10_000,
                us_dspark=st["us_dspark"] + 20_000,
                us_overlap_saved=st["us_overlap_saved"] + 800_000,
            )
            frames_phase1.append(
                eng.ingest(now_mono=float(t), stats=dict(st), stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
            )
        # First 2 ticks hold cleanly; by tick 5 (index 2) hold expires and tracks live 80 ms/win
        self.assertAlmostEqual(frames_phase1[0].hidden_ms or 0.0, 10.0, places=2)
        self.assertAlmostEqual(frames_phase1[1].hidden_ms or 0.0, 10.0, places=2)
        self.assertAlmostEqual(frames_phase1[2].hidden_ms or 0.0, 80.0, places=2)
        self.assertAlmostEqual(frames_phase1[-1].hidden_ms or 0.0, 80.0, places=2)

        # Ticks 11..16: still 1 prefill/s, step true hidden down to 30 ms/win -> sliding 3s window must follow!
        last_f = None
        for t in range(11, 17):
            st = dict(
                st,
                prefill_calls=st["prefill_calls"] + 1,
                window_calls=st["window_calls"] + 10,
                window_rows=st["window_rows"] + 100,
                pingpong_calls=st["pingpong_calls"] + 10,
                us_l0_to_k=st["us_l0_to_k"] + 100_000,
                us_rtx_upper_only=st["us_rtx_upper_only"] + 50_000,
                us_upper_total=st["us_upper_total"] + 200_000,
                us_mac_gpu=st["us_mac_gpu"] + 300_000,
                us_mac_wall=st["us_mac_wall"] + 400_000,
                us_wire_rtt=st["us_wire_rtt"] + 500_000,
                us_lm_head=st["us_lm_head"] + 10_000,
                us_dspark=st["us_dspark"] + 20_000,
                us_overlap_saved=st["us_overlap_saved"] + 300_000,
            )
            last_f = eng.ingest(now_mono=float(t), stats=dict(st), stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        assert last_f is not None
        self.assertAlmostEqual(last_f.hidden_ms or 0.0, 30.0, places=2)

    def test_mid_prefill_attach_never_poisons_last_clean_mac(self) -> None:
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: None)
        health = {"live": {"decode_tokens_per_second": 100.0}, "connections": 1, "waiting": 0}
        # Tick 1: attach mid-prefill with huge temporary spike
        st1 = {
            "ok": 1, "stats_schema": 1, "local_layers": 20, "max_slots": 16,
            "prefill_calls": 2, "window_calls": 100, "window_rows": 1000, "pingpong_calls": 100,
            "us_l0_to_k": 1_000_000, "us_rtx_upper_only": 500_000, "us_upper_total": 2_000_000,
            "us_mac_gpu": 8_000_000, "us_mac_wall": 9_000_000, "us_wire_rtt": 10_000_000,
            "us_lm_head": 100_000, "us_dspark": 200_000, "us_overlap_saved": 7_000_000,
        }
        eng.ingest(now_mono=1.0, stats=st1, stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        self.assertIsNone(eng._last_clean_mac)

        # Tick 2: unwinds back to clean post-prefill totals
        st2 = dict(
            st1, window_calls=110, window_rows=1100, pingpong_calls=110,
            us_l0_to_k=1_100_000, us_rtx_upper_only=550_000, us_upper_total=2_200_000,
            us_mac_gpu=2_200_000, us_mac_wall=2_750_000, us_wire_rtt=3_300_000,
            us_lm_head=110_000, us_dspark=220_000, us_overlap_saved=1_100_000,
        )
        eng.ingest(now_mono=2.0, stats=st2, stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        self.assertIsNone(eng._last_clean_mac)

        # Tick 3: normal decode tick (+10 windows, +100_000 us_overlap_saved -> 10.0 ms/win)
        st3 = dict(
            st2, window_calls=120, window_rows=1200, pingpong_calls=120,
            us_l0_to_k=1_200_000, us_rtx_upper_only=600_000, us_upper_total=2_400_000,
            us_mac_gpu=2_400_000, us_mac_wall=3_000_000, us_wire_rtt=3_600_000,
            us_lm_head=120_000, us_dspark=240_000, us_overlap_saved=1_200_000,
        )
        f3 = eng.ingest(now_mono=3.0, stats=st3, stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        self.assertAlmostEqual(f3.hidden_ms or 0.0, 10.0, places=2)
        self.assertAlmostEqual(f3.mac_wall_ms, 25.0, places=2)
        self.assertIsNotNone(eng._last_clean_mac)

    def test_render_monitor_svg_handles_offline_and_missing_fields(self) -> None:
        eng_off = mon.MonitorEngine(model_slug=None, window_s=3, swap_probe_fn=lambda: None)
        f_off = eng_off.ingest(
            now_mono=1.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, once_mode=True
        )
        svg_off = mon.render_monitor_svg(f_off)
        root_off = ET.fromstring(svg_off)
        self.assertTrue(root_off.tag.endswith("svg"))
        self.assertNotIn("L0–19", svg_off)
        self.assertNotIn("L20–39", svg_off)

        # Active step timers with unknown layers and hidden_ms=None
        f_partial = mon.MonitorFrame(
            mode="live", state="ACTIVE", model="custom-model", local_layers=None, total_layers=None,
            tp_size=1, ep_world=1, drafter=None, active_slots=1, max_slots=8, waiting_slots=0,
            tok_s=50.0, sparkline=[50.0], window_label="3s avg", idle_seconds=None,
            step_ms=20.0, hidden_ms=None, hidden_pct=None, speedup_x=None, windows_per_s=10.0,
            avg_rows=4.0, avg_rpcs=None, has_step_timers=True, l0_to_k_ms=5.0, rtx_upper_ms=5.0,
            exposed_wait_ms=8.0, lm_dspark_ms=2.0, serial_ms=20.0, actual_ms=20.0, mac_wall_ms=0.0,
            has_rpc=False, rpc_rtt_ms=0.0, rpc_gpu_ms=0.0, rpc_worker_ms=0.0, rpc_wire_ms=0.0,
            wire_tx_gbps=None, wire_rx_gbps=None, residency=[], guards=[], sources=[], caption="",
        )
        svg_p = mon.render_monitor_svg(f_partial)
        self.assertTrue(ET.fromstring(svg_p).tag.endswith("svg"))
        self.assertIn("unmeasured", svg_p)
        self.assertIn("layer split unknown", svg_p)
        txt_p = mon.render_monitor_text(f_partial, width=94, color_mode="none")
        self.assertNotIn("serial", txt_p)
        self.assertNotIn("├", txt_p)
        self.assertIn("20.0 ms", txt_p)
        txt_off = mon.render_monitor_text(f_off, width=94, color_mode="none")
        self.assertIn("! OFFLINE", txt_off)
        self.assertIn("offline", txt_off)
        self.assertIn(mon._big_rows("-.-")[1], txt_off)

    def test_width_safety_with_help_dual_mac_and_lifetime_mean(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        frame = mon.MonitorFrame(
            **{
                **frame.__dict__,
                "window_label": "lifetime mean",
                "sources": [
                    mon.SourceStatus("stats", True, "127.0.0.1:28131"),
                    mon.SourceStatus("api", True, "127.0.0.1:28130"),
                    mon.SourceStatus("r0", True, "198.51.100.2:29950"),
                    mon.SourceStatus("r1", True, "198.51.100.3:29950"),
                ],
            }
        )
        for w in (96, 80):
            txt = mon.render_monitor_text(frame, width=w, color_mode="256", show_help=True)
            lines = txt.splitlines()
            self.assertLessEqual(len(lines), 23, f"width={w} exceeded 23 rows: {len(lines)}")
            for idx, ln in enumerate(lines):
                self.assertLessEqual(mon._vis_len(ln), w, f"width={w} line {idx} overflowed ({mon._vis_len(ln)} > {w}): {ln!r}")

    def test_non_finite_json_and_failed_poll_live_idle(self) -> None:
        self.assertIsNone(mon._int_opt({"x": float("nan")}, "x"))
        self.assertIsNone(mon._int_opt({"x": float("inf")}, "x"))
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: None)
        # First poll fails (stats=None)
        eng.ingest(now_mono=1.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={})
        # Second poll succeeds on an IDLE coordinator with nonzero lifetime window_calls and NaN connections
        f_idle = eng.ingest(
            now_mono=2.0,
            stats={
                "ok": 1, "stats_schema": 1, "local_layers": 20, "max_slots": 16,
                "window_calls": 5000, "window_rows": 10000, "pingpong_calls": 5000,
                "us_l0_to_k": 5_000_000, "us_rtx_upper_only": 2_000_000, "us_upper_total": 8_000_000,
                "us_mac_gpu": 9_000_000, "us_mac_wall": 10_000_000, "us_wire_rtt": 12_000_000,
                "us_lm_head": 500_000, "us_dspark": 1_000_000, "us_overlap_saved": 4_000_000,
            },
            stats_ok=True,
            health={"live": {"decode_tokens_per_second": 0.0}, "connections": float("nan"), "waiting": 0},
            api_ok=True,
            metrics=None,
            workers={},
        )
        self.assertEqual(f_idle.state, "IDLE")
        self.assertIsNone(f_idle.active_slots)

    def test_live_http_once_json_end_to_end(self) -> None:
        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"live": {"decode_tokens_per_second": 142.3}, "connections": 5, "waiting": 1}).encode("utf-8")
                elif self.path == "/afd_stats":
                    body = json.dumps({
                        "ok": 1, "stats_schema": 1, "local_layers": 20, "max_slots": 16,
                        "gpu_vram_used_bytes": [86 << 30, 86 << 30], "gpu_vram_total_bytes": [96 << 30, 96 << 30],
                        "mac_metal_active_bytes": 68 << 30, "mac_metal_limit_bytes": 78 << 30,
                        "host_rss_bytes": 5 << 30, "engram_bytes": 188 << 30,
                        "window_calls": 20, "window_rows": 400, "pingpong_calls": 20,
                        "us_l0_to_k": 400_000, "us_rtx_upper_only": 200_000, "us_upper_total": 800_000,
                        "us_mac_gpu": 1_000_000, "us_mac_wall": 1_200_000, "us_wire_rtt": 1_600_000,
                        "us_lm_head": 40_000, "us_dspark": 100_000, "us_overlap_saved": 600_000,
                        "fp8_wire_enabled": False, "fp8_wire_calls": 0,
                        "mac_reserve_overflows": 0, "mac_max_mid_pass_growth": 0, "dspark_block": 7,
                    }).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            res = mon.run_monitor_cmd(
                SimpleNamespace(
                    model="deepseek-v41-flash",
                    coordinator="127.0.0.1",
                    port=port,
                    stats_port=port,
                    api_key=None,
                    token=None,
                    worker=[],
                    replay=None,
                    render_svg=None,
                    window=3,
                    width=96,
                    color="none",
                    once=True,
                    json=True,
                )
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "live")
            self.assertEqual(res["state"], "ACTIVE")
            self.assertAlmostEqual(res["tok_s"], 142.3, places=1)
            self.assertEqual(res["active_slots"], 4)
            self.assertEqual(res["waiting_slots"], 1)
            self.assertEqual(res["window_label"], "lifetime mean")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_adaptive_theme_osc11_pty_and_no_leak_on_once(self) -> None:
        import os
        import time
        from unittest import mock

        tty_yes = _FakeTTY(True)
        # Unconfirmed COLORFGBG returns confirmed=False so monitor uses adaptive (SGR 39) instead of near-black
        with mock.patch.dict(os.environ, {"COLORFGBG": "0;15"}, clear=False):
            with mock.patch.object(pal, "_probe_osc11_light", return_value=None):
                hint, confirmed = pal.detect_theme_with_confidence(tty_yes, requested="auto", probe_osc11=True)
                self.assertEqual((hint, confirmed), ("light", False))
            with mock.patch.object(pal, "_probe_osc11_light", return_value=False):
                hint2, confirmed2 = pal.detect_theme_with_confidence(tty_yes, requested="auto", probe_osc11=True)
                self.assertEqual((hint2, confirmed2), ("dark", True))
        # Explicit --theme is always confirmed
        self.assertEqual(pal.detect_theme_with_confidence(tty_yes, {}, requested="light", probe_osc11=False), ("light", True))
        # Adaptive palette emits SGR 39 for INK1/INK2 and never near-black or near-white RGB
        self.assertEqual(pal.fg_escape("INK1", "truecolor", theme="adaptive"), "\x1b[1;39m")
        self.assertEqual(pal.fg_escape("INK2", "truecolor", theme="adaptive"), "\x1b[39m")
        rendered_ad = mon.render_monitor_text(mon.frame_from_receipt(HERO_RECEIPT), width=94, color_mode="truecolor", theme="adaptive")
        self.assertIn("\x1b[1;39m", rendered_ad)
        self.assertNotIn("38;2;17;22;29", rendered_ad)
        self.assertNotIn("38;2;240;244;248", rendered_ad)
        # Adaptive accents stay >= 3.0:1 on BOTH dark and light nominal planes (both truecolor hex AND xterm-256!)
        def _xterm256_hex(idx: int) -> str:
            if idx < 232:
                n = idx - 16
                vals = (0, 95, 135, 175, 215, 255)
                return f"#{vals[n // 36]:02X}{vals[(n % 36) // 6]:02X}{vals[n % 6]:02X}"
            v = 8 + (idx - 232) * 10
            return f"#{v:02X}{v:02X}{v:02X}"

        self.assertEqual(pal.TUI_ADAPTIVE_TOKENS["INK3"].ansi256, 243)
        self.assertEqual(pal.TUI_ADAPTIVE_TOKENS["INK3"].ansi16, "bright_black")
        for bg in pal.TUI_NOMINAL_BG.values():
            for tok_name in ("INK3", "INK4", "CYAN", "CYAN_FILL", "CUDA_0", "CUDA_1", "CUDA_1_INK", "METAL_0", "METAL_1", "METAL_1_INK", "WARN", "FAULT"):
                tok = pal.TUI_ADAPTIVE_TOKENS[tok_name]
                self.assertGreaterEqual(pal.contrast_ratio(tok.hex, bg), 3.0, f"hex {tok_name} vs {bg}")
                self.assertGreaterEqual(pal.contrast_ratio(_xterm256_hex(tok.ansi256), bg), 3.0, f"256({tok.ansi256}) {tok_name} vs {bg}")

        # Real PTY harness for _probe_osc11_light + DA1 sentinel drain
        if hasattr(os, "openpty"):
            import select as _select
            for reply_bytes, expected in (
                (b"\x1b]11;rgb:0808/0909/0b0b\x07\x1b[?62;c", False),
                (b"\x1b]11;rgb:ffff/ffff/ffff\x07\x1b[?62;c", True),
                (b"\x1b[?62;c", None),
            ):
                master_fd, slave_fd = os.openpty()
                try:
                    seen_query: list[bytes] = []

                    def _responder(queries: list[bytes], mfd: int = master_fd, payload: bytes = reply_bytes) -> None:
                        try:
                            ready, _, _ = _select.select([mfd], [], [], 0.5)
                            if ready:
                                queries.append(os.read(mfd, 64))
                                os.write(mfd, payload)
                        except OSError:
                            pass

                    th = threading.Thread(target=_responder, args=(seen_query,), daemon=True)
                    th.start()
                    with os.fdopen(os.dup(slave_fd), "r", encoding="utf-8") as slave_in, \
                         os.fdopen(os.dup(slave_fd), "w", encoding="utf-8") as slave_out:
                        with mock.patch.object(os, "tcgetpgrp", return_value=os.getpgrp()):
                            t0 = time.monotonic()
                            res = pal._probe_osc11_light(stdin=slave_in, stdout=slave_out, timeout_s=0.35)
                            elapsed = time.monotonic() - t0
                    th.join(timeout=1.0)
                    self.assertTrue(seen_query and b"\x1b]11;?\x07\x1b[c" in seen_query[0], seen_query)
                    self.assertIs(res, expected)
                    # DA1 sentinel makes silent-OSC11 terminals return promptly instead of waiting full timeout
                    self.assertLess(elapsed, 0.25)
                finally:
                    os.close(master_fd)
                    os.close(slave_fd)

        # --once on a TTY must NEVER call _probe_osc11_light
        with mock.patch.object(pal, "_probe_osc11_light", side_effect=AssertionError("OSC 11 probed on --once")):
            with mock.patch.object(sys, "stdout", _FakeTTY(True)), mock.patch.object(sys, "stdin", _FakeTTY(True)):
                res_once = mon.run_monitor_cmd(
                    SimpleNamespace(
                        replay=str(HERO_RECEIPT), render_svg=None, json=False, once=True,
                        window=3, interval=0.5, width=94, height=None, color="truecolor", theme="auto", ply_mode="auto",
                    )
                )
                self.assertTrue(res_once["ok"])

    def test_ssh_term_color_modes_and_ply_mode_auto(self) -> None:
        tty_yes = _FakeTTY(True)
        for term_val in ("xterm-ghostty", "xterm-kitty", "foot", "foot-extra", "alacritty", "wezterm", "tmux-direct", "xterm-direct"):
            self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": term_val}), "truecolor", term_val)
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "xterm-custom"}), "256")
        for term16 in ("xterm-color", "xterm-16color", "xterm-mono"):
            self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": term16}), "16", term16)
        # GNU screen 4.x without TMUX (or with STY set even inside tmux) caps at 256 even if COLORTERM/ITERM_SESSION_ID leaked in
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "screen", "COLORTERM": "truecolor", "ITERM_SESSION_ID": "1"}), "256")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "screen-256color", "COLORTERM": "truecolor"}), "256")
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "screen.xterm-256color", "TMUX": "/tmp/tmux", "STY": "1234.pts", "COLORTERM": "truecolor"}), "256")
        # Inside tmux (without STY) with COLORTERM=truecolor, truecolor stays enabled
        self.assertEqual(pal.detect_color_mode(tty_yes, {"TERM": "screen-256color", "TMUX": "/tmp/tmux", "COLORTERM": "truecolor"}), "truecolor")
        # Auto ply-mode: Terminal.app -> rows, modern terminals -> solid, explicit overrides win
        self.assertEqual(pal.detect_ply_mode({"TERM_PROGRAM": "Apple_Terminal"}, requested="auto"), "rows")
        self.assertEqual(pal.detect_ply_mode({"TERM_PROGRAM": "iTerm.app"}, requested="auto"), "solid")
        self.assertEqual(pal.detect_ply_mode({"TERM_PROGRAM": "Apple_Terminal"}, requested="solid"), "solid")
        self.assertEqual(pal.detect_ply_mode({"TERM_PROGRAM": "iTerm.app"}, requested="rows"), "rows")

    def test_local_swap_provenance_and_malformed_telemetry(self) -> None:
        # Operator laptop (auto, no local worker process, no local worker socket, even with loopback/OFFLINE):
        # high local swap must NEVER raise FAULT and shows explicit "this Mac swap" provenance
        eng_remote = mon.MonitorEngine(
            model_slug="deepseek-v41-flash",
            swap_probe_fn=lambda: 1536.25,
            local_swap_mode="auto",
            local_worker_probe_fn=lambda: False,
        )
        f_rem = eng_remote.ingest(now_mono=1.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, once_mode=True)
        g_rem = [g for g in f_rem.guards if g.label == "this Mac swap"][0]
        self.assertFalse(g_rem.breach)
        self.assertTrue(g_rem.dim)
        txt_rem = mon.render_monitor_text(f_rem, width=96, color_mode="none")
        self.assertIn("this Mac swap 1536.25 MB", txt_rem)
        self.assertNotIn("! this Mac swap", txt_rem)
        self.assertNotIn("! local Mac swap", txt_rem)

        # Rig Mac running hybridafd-mac-worker locally (even pointing at remote --coordinator without --worker):
        # nonzero swap raises FAULT with "local Mac swap" provenance preserved
        eng_rig = mon.MonitorEngine(
            model_slug="deepseek-v41-flash",
            swap_probe_fn=lambda: 1536.25,
            local_swap_mode="auto",
            local_worker_probe_fn=lambda: True,
        )
        f_rig = eng_rig.ingest(now_mono=1.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, once_mode=True)
        g_rig = [g for g in f_rig.guards if g.label == "local Mac swap"][0]
        self.assertTrue(g_rig.breach)
        txt_rig = mon.render_monitor_text(f_rig, width=96, color_mode="none")
        self.assertIn("! local Mac swap 1536.25 MB", txt_rig)

        # Rig Mac with connected local worker socket (getsockname == getpeername, e.g. --worker <own-LAN-ip>)
        f_sock = eng_remote.ingest(
            now_mono=2.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={},
            once_mode=True, has_local_worker_socket=True,
        )
        self.assertTrue([g for g in f_sock.guards if g.label == "local Mac swap"][0].breach)

        # Explicit --local-swap-guard on / off overrides
        eng_on = mon.MonitorEngine(model_slug="deepseek-v41-flash", swap_probe_fn=lambda: 50.0, local_swap_mode="on", local_worker_probe_fn=lambda: False)
        self.assertTrue([g for g in eng_on.ingest(now_mono=1.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, once_mode=True).guards if g.label == "local Mac swap"][0].breach)
        eng_off = mon.MonitorEngine(model_slug="deepseek-v41-flash", swap_probe_fn=lambda: 50.0, local_swap_mode="off", local_worker_probe_fn=lambda: True)
        self.assertFalse([g for g in eng_off.ingest(now_mono=1.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, once_mode=True).guards if g.label == "this Mac swap"][0].breach)

        # Malformed / non-finite telemetry payloads must never raise
        eng_bad = mon.MonitorEngine(model_slug=None, swap_probe_fn=lambda: None)
        f_bad = eng_bad.ingest(
            now_mono=1.0,
            stats={
                "stats_schema": 1,
                "local_layers": "twenty",
                "dspark_block": "abc",
                "gpu_vram_total_bytes": ["bad", float("inf"), 96 << 30],
                "gpu_vram_used_bytes": [None, "x", 80 << 30],
            },
            stats_ok=True,
            health={"live": {"decode_tokens_per_second": float("nan")}, "connections": "bad"},
            api_ok=True,
            metrics=None,
            workers={"r0": {"start_layer": "x", "num_layers": None, "metal_active_bytes": "bad", "metal_limit_bytes": 100}},
            worker_meta={"r0": {"model_info": {"total_layers": "nan"}, "worker_info": {"ep_world": "two"}}},
            once_mode=True,
        )
        txt_bad = mon.render_monitor_text(f_bad, width=94, color_mode="none")
        self.assertIn("HybridAFD", txt_bad)

    def test_small_terminal_autowrap_sigquit_dumb_and_ascii_stdout(self) -> None:
        import os
        import signal
        from unittest import mock

        # Small terminal (< 72x16) notice never overflows rows or columns
        small = mon._render_too_small(60, 12, "truecolor", "dark")
        small_lines = small.splitlines()
        self.assertLessEqual(len(small_lines), 12)
        self.assertTrue(all(mon._vis_len(ln) <= 60 for ln in small_lines))
        self.assertIn("72×16", mon.ANSI_RE.sub("", small))

        # _TerminalSession disables/restores auto-wrap (?7l / ?7h) and registers SIGQUIT
        out_buf = io.StringIO()
        in_buf = io.StringIO()
        with mon._TerminalSession(stdin=in_buf, stdout=out_buf) as term:
            if hasattr(signal, "SIGQUIT"):
                self.assertIn(signal.SIGQUIT, term._prev_handlers)
        esc_out = out_buf.getvalue()
        self.assertIn("\x1b[?7l", esc_out)
        self.assertIn("\x1b[?7h", esc_out)

        # Late OSC 11 / DA1 replies and F1/F2/F3 SS3/CSI function keys must NEVER leak as r/?/p/q keypresses
        r_fd, w_fd = os.pipe()
        try:
            os.write(w_fd, b"\x1b]11;rgb:ffff/ffff/ffff\x07\x1b[?62;4c\x1bOP\x1bOQ\x1bOR\x1b[Ax")
            os.close(w_fd)
            w_fd = -1
            term_esc = mon._TerminalSession(stdin=io.StringIO(), stdout=io.StringIO())
            term_esc._fd = r_fd
            keys = []
            for _ in range(10):
                k = term_esc.read_key(0.02)
                if k is not None:
                    keys.append(k)
            self.assertEqual(keys, ["x"])
        finally:
            if w_fd >= 0:
                os.close(w_fd)
            os.close(r_fd)

        # Non-UTF-8 (ASCII) stdout never crashes with UnicodeEncodeError
        raw_bytes = io.BytesIO()
        ascii_stream = io.TextIOWrapper(raw_bytes, encoding="ascii")
        mon._safe_write(ascii_stream, mon.render_monitor_text(mon.frame_from_receipt(HERO_RECEIPT), width=94, color_mode="none"))
        ascii_stream.flush()
        self.assertIn(b"HybridAFD", raw_bytes.getvalue())

        # TERM=dumb runs one-shot without alt-screen escape sequences
        dumb_out = _FakeTTY(True)
        with mock.patch.dict(os.environ, {"TERM": "dumb"}, clear=False):
            with mock.patch.object(sys, "stdout", dumb_out), mock.patch.object(sys, "stdin", _FakeTTY(True)):
                rc_dumb = mon.run_monitor_cmd(
                    SimpleNamespace(
                        replay=str(HERO_RECEIPT), render_svg=None, json=False, once=False,
                        window=3, interval=0.5, width=94, height=None, color="auto", theme="auto", ply_mode="auto",
                    )
                )
        self.assertTrue(rc_dumb["ok"])
        self.assertNotIn("\x1b[?1049h", dumb_out.getvalue())
        self.assertIn("HybridAFD", dumb_out.getvalue())

    def test_replay_real_phase_sequence_and_footer_keys(self) -> None:
        seq = mon.replay_frames_from_receipt(HERO_RECEIPT)
        self.assertGreaterEqual(len(seq), 6)  # peak C=8, IDLE, PREFILL, C=1, C=2, C=4
        # Starts on peak frame (508.05 tok/s, C=16)
        self.assertAlmostEqual(seq[0][0].tok_s or 0.0, 508.05, places=2)
        self.assertEqual(seq[0][0].active_slots, 16)
        states = [f.state for f, _ in seq]
        badges = [f.activity_badge for f, _ in seq]
        self.assertIn("IDLE", states)
        self.assertIn("PREFILL", badges)
        # IDLE frame has no synthetic idle_seconds or live RPC
        idle_frame = [f for f, _ in seq if f.state == "IDLE"][0]
        self.assertIsNone(idle_frame.idle_seconds)
        self.assertFalse(idle_frame.has_rpc)
        # PREFILL frame shows ONLY real measured cold_prefill_tok_s (no synthetic busy %, slots, wire, or DSpark)
        pre_frame = [f for f, _ in seq if f.activity_badge == "PREFILL"][0]
        self.assertAlmostEqual(pre_frame.prefill_tok_s or 0.0, 12466.92, places=1)
        self.assertEqual(pre_frame.prefill_busy_pct, 0.0)
        self.assertIsNone(pre_frame.active_slots)
        self.assertIsNone(pre_frame.dspark_avg_accepted)
        self.assertFalse(pre_frame.has_rpc)
        self.assertTrue(pre_frame.step_stale)
        pre_txt = mon.render_monitor_text(pre_frame, width=94, color_mode="none")
        self.assertNotIn("% busy", pre_txt)
        self.assertNotIn("RTT", pre_txt)
        # Single-phase C=1 sparkline renders "C=1", never "C=1→C=1"
        c1_frame = [f for f, _ in seq if f.active_slots == 1 and f.activity_badge == "DECODE"][0]
        self.assertAlmostEqual(c1_frame.tok_s or 0.0, 163.20, places=2)
        c1_txt = mon.render_monitor_text(c1_frame, width=94, color_mode="none")
        self.assertNotIn("C=1→C=1", c1_txt)
        # Replay footer omits dead `w ` window key and advertises `r rows` & `t theme`
        rep_txt = mon.render_monitor_text(seq[0][0], width=94, color_mode="none")
        rep_ftr = rep_txt.splitlines()[-1]
        self.assertNotIn("w window", rep_ftr)
        self.assertIn("r rows", rep_ftr)
        self.assertIn("t theme", rep_ftr)
        # Live footer keeps `w 1s/3s/10s` plus `r`/`t`
        live_f = dataclasses.replace(seq[0][0], mode="live")
        live_ftr = mon.render_monitor_text(live_f, width=94, color_mode="none").splitlines()[-1]
        self.assertIn("w 1s/3s/10s", live_ftr)
        self.assertIn("r/t", live_ftr)
        live_ftr_wide = mon.render_monitor_text(live_f, width=104, color_mode="none").splitlines()[-1]
        self.assertIn("r rows", live_ftr_wide)

    def test_all_catalog_metal_workers_and_ssh_tunnel_loopback_swap_guard(self) -> None:
        import os
        import time
        from unittest import mock

        # 1. Every catalog metal_workers[*].install_relpath basename must be detected by catalog_metal_worker_names()
        cat_raw = json.loads((REPO_ROOT / "models" / "catalog.json").read_text(encoding="utf-8"))
        metal_workers = cat_raw.get("metal_workers") or {}
        self.assertGreaterEqual(len(metal_workers), 1)
        expected_names = {Path(v["install_relpath"]).name for v in metal_workers.values() if isinstance(v, dict) and v.get("install_relpath")}
        detected_names = mon.catalog_metal_worker_names()
        for name in expected_names:
            self.assertIn(name, detected_names, f"Missing catalog metal worker name: {name}")
            # Verify local_mac_worker_pids matches both full path and bare name from ps output
            fake_ps = SimpleNamespace(returncode=0, stdout=f"  123 /usr/bin/ssh\n 4242 /Users/test/.build/bin/{name}\n 5000 {name}\n")
            with mock.patch.object(mon.sys, "platform", "darwin"), mock.patch.object(mon.subprocess, "run", return_value=fake_ps):
                self.assertEqual(mon.local_mac_worker_pids(), {4242, 5000}, name)

        # 2. Loopback --worker over `ssh -L` tunnel (worker_pid NOT in local_mac_worker_pids) must NOT raise FAULT
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        wport = srv.getsockname()[1]
        stop_ev = threading.Event()
        remote_pid = 88888

        def _serve_worker() -> None:
            srv.settimeout(0.2)
            while not stop_ev.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(1.0)
                    try:
                        while True:
                            rh = mon._recv_exact(conn, mon.AFD_HDR_SZ)
                            magic, op, _fl, seq_n, plen = struct.unpack(mon.AFD_HDR_FMT, rh)
                            if plen:
                                mon._recv_exact(conn, plen)
                            if op == mon.AFD_OP_HELLO:
                                body = struct.pack(mon.HELLO_RESP_FMT, 0, mon.AFD_PROTO_VERSION)
                            elif op == mon.AFD_OP_MODEL_INFO:
                                body = struct.pack(mon.MODEL_INFO_FMT, 5120, 1536, 384, 6, 40, 0, 0, mon.AFD_PROTO_VERSION)
                            elif op == mon.AFD_OP_HEALTH:
                                body = struct.pack(
                                    mon.MAC_HEALTH_FMT,
                                    0, 20, 20, 2, 128, 2688, 0, remote_pid,
                                    60 << 30, 60 << 30, 78 << 30,
                                    60 << 30, 60 << 30, 78 << 30,
                                    1 << 30, 2 << 30, 10, 100, 0, 0, 1000, 1200,
                                )
                            else:
                                break
                            conn.sendall(struct.pack(mon.AFD_HDR_FMT, magic, op, 0, seq_n, len(body)) + body)
                    except Exception:
                        pass

        th = threading.Thread(target=_serve_worker, daemon=True)
        th.start()
        try:
            args_ns = SimpleNamespace(
                model="deepseek-v41-flash", coordinator="127.0.0.1", port=1, stats_port=2,
                api_key=None, token=None, worker=[f"127.0.0.1:{wport}"], replay=None, render_svg=None,
                window=3, interval=0.5, width=96, height=None, color="none", theme="auto",
                ply_mode="auto", local_swap_guard="auto", once=True, json=True,
            )
            # Case A: ssh -L forwarded worker (no matching local worker PID) -> dim "this Mac swap", breach=False
            with mock.patch.object(mon, "read_local_macos_swap_mb", return_value=12.5), \
                 mock.patch.object(mon, "local_mac_worker_pids", return_value=set()):
                res_tun = mon.run_monitor_cmd(args_ns)
            g_tun = [g for g in res_tun["guards"] if "swap" in g["label"]][0]
            self.assertEqual(g_tun["label"], "this Mac swap")
            self.assertFalse(g_tun["breach"])

            # Case B: real local worker on 127.0.0.1 (worker_pid matches local_mac_worker_pids) -> "local Mac swap", breach=True
            with mock.patch.object(mon, "read_local_macos_swap_mb", return_value=12.5), \
                 mock.patch.object(mon, "local_mac_worker_pids", return_value={remote_pid}):
                res_loc = mon.run_monitor_cmd(args_ns)
            g_loc = [g for g in res_loc["guards"] if "swap" in g["label"]][0]
            self.assertEqual(g_loc["label"], "local Mac swap")
            self.assertTrue(g_loc["breach"])
        finally:
            stop_ev.set()
            srv.close()
            th.join(timeout=1.0)

        # 3. Split-delivery F1 (35ms gaps between ESC, O, P) is still completely drained by read_key()
        r_fd, w_fd = os.pipe()
        try:
            def _slow_f1() -> None:
                try:
                    for ch in (b"\x1b", b"O", b"P"):
                        os.write(w_fd, ch)
                        time.sleep(0.035)
                    os.write(w_fd, b"z")
                finally:
                    os.close(w_fd)

            t_f1 = threading.Thread(target=_slow_f1, daemon=True)
            t_f1.start()
            term_f1 = mon._TerminalSession(stdin=io.StringIO(), stdout=io.StringIO())
            term_f1._fd = r_fd
            got: list[str] = []
            for _ in range(6):
                k = term_f1.read_key(0.15)
                if k is not None:
                    got.append(k)
            t_f1.join(timeout=1.0)
            self.assertEqual(got, ["z"])
        finally:
            os.close(r_fd)

    def test_live_running_tokens_inactive_stub_rejection_and_sidecar_contract(self) -> None:
        # 1. Live TensorFold /metrics reports gen_running mid-stream while gen_total stays flat until EOS.
        eng = mon.MonitorEngine(model_slug=None, window_s=1, poll_interval_s=0.5, swap_probe_fn=lambda: None)
        st = {
            "ok": 1,
            "stats_schema": 1,
            "model": "deepseek-v41-flash",
            "total_layers": 40,
            "local_layers": 20,
            "max_slots": 8,
            "gpu_vram_used_bytes": [89_000_000_000, 89_000_000_000],
            "gpu_vram_total_bytes": [101_973_491_712, 101_973_491_712],
            "window_calls": 10,
            "window_rows": 40,
            "pingpong_calls": 10,
            "us_l0_to_k": 60_000,
            "us_upper_total": 160_000,
            "us_rtx_upper_only": 50_000,
            "us_mac_gpu": 150_000,
            "us_mac_wall": 200_000,
            "us_wire_rtt": 220_000,
            "us_lm_head": 10_000,
            "us_dspark": 10_000,
            "us_overlap_saved": 80_000,
        }
        m0 = mon.parse_prometheus_metrics(
            "tensorfold:requests_running 1\n"
            "tensorfold:requests_waiting 0\n"
            "tensorfold:generation_tokens_running 100\n"
            "tensorfold:generation_tokens_total 500\n"
        )
        m1 = mon.parse_prometheus_metrics(
            "tensorfold:requests_running 1\n"
            "tensorfold:requests_waiting 0\n"
            "tensorfold:generation_tokens_running 220\n"
            "tensorfold:generation_tokens_total 500\n"
        )
        m2 = mon.parse_prometheus_metrics(
            "tensorfold:requests_running 0\n"
            "tensorfold:requests_waiting 0\n"
            "tensorfold:generation_tokens_running 0\n"
            "tensorfold:generation_tokens_total 750\n"
        )
        m3 = mon.parse_prometheus_metrics(
            "tensorfold:requests_running 1\n"
            "tensorfold:requests_waiting 0\n"
            "tensorfold:generation_tokens_running 50\n"
            "tensorfold:generation_tokens_total 750\n"
        )
        m4_cancel = mon.parse_prometheus_metrics(
            "tensorfold:requests_running 0\n"
            "tensorfold:requests_waiting 0\n"
            "tensorfold:generation_tokens_running 0\n"
            "tensorfold:generation_tokens_total 750\n"
        )
        f0 = eng.ingest(now_mono=10.0, stats=st, stats_ok=True, health={"status": "ok"}, api_ok=True, metrics=m0, workers={})
        self.assertEqual(f0.model, "deepseek-v41-flash")
        self.assertEqual(f0.total_layers, 40)
        self.assertEqual(f0.tp_size, 2)
        f1 = eng.ingest(now_mono=11.0, stats=st, stats_ok=True, health={"status": "ok"}, api_ok=True, metrics=m1, workers={})
        self.assertAlmostEqual(f1.tok_s or 0.0, 120.0, places=2)
        # Transition from running -> completed smoothly counts final 30 tokens (500+220=720 -> 750+0=750)
        f2 = eng.ingest(now_mono=12.0, stats=st, stats_ok=True, health={"status": "ok"}, api_ok=True, metrics=m2, workers={})
        self.assertAlmostEqual(f2.tok_s or 0.0, 30.0, places=2)
        # Cancelled stream dropping gen_running clamps cleanly to 0.0 (never negative)
        eng.ingest(now_mono=13.0, stats=st, stats_ok=True, health={"status": "ok"}, api_ok=True, metrics=m3, workers={})
        f4 = eng.ingest(now_mono=14.0, stats=st, stats_ok=True, health={"status": "ok"}, api_ok=True, metrics=m4_cancel, workers={})
        self.assertEqual(f4.tok_s, 0.0)

        # 1b. Monotone windowing: in a 3s window with two 30 tok/s streams, cancelling one stream
        #     that drops 1,000 uncredited running tokens must NOT poison tok_s to 0.0 while the
        #     other stream continues decoding.
        eng3 = mon.MonitorEngine(model_slug=None, window_s=3, poll_interval_s=0.5, swap_probe_fn=lambda: None)
        # t=0.0..1.0: two streams decoding at 30 tok/s each (+30 tok/tick); stream 1 has 1000 running tokens
        ticks = [
            (0.0, 2, 1000, 0),
            (0.5, 2, 1030, 0),
            (1.0, 2, 1060, 0),
            # t=1.5: stream 1 cancels (-1000 uncredited), stream 2 emits +15 -> running drops from 1060 to 75
            (1.5, 1, 75, 0),
            (2.0, 1, 90, 0),
            (2.5, 1, 105, 0),
            (3.0, 1, 120, 0),
            (3.5, 1, 135, 0),
            (4.0, 1, 150, 0),
        ]
        post_drop_rates: list[float] = []
        for t_m, running_reqs, gen_run, gen_tot in ticks:
            mm = {
                "requests_running": float(running_reqs),
                "requests_waiting": 0.0,
                "gen_running": float(gen_run),
                "gen_total": float(gen_tot),
            }
            fr = eng3.ingest(now_mono=t_m, stats=st, stats_ok=True, health={"status": "ok"}, api_ok=True, metrics=mm, workers={})
            if t_m >= 1.5:
                post_drop_rates.append(fr.tok_s or 0.0)
        self.assertTrue(all(r > 15.0 for r in post_drop_rates), f"expected surviving stream rate > 15 tok/s, got {post_drop_rates}")

        # 1c. Finish-gap dip-then-credit: TensorFold drops a finished reply from gen_running before
        #     the HTTP thread defer credits gen_total. Verify zero double-counting across both a
        #     1,000-token reply (3s and 10s windows) and a 32x512 batch finish at 30 tok/s true rate.
        for win_s, batch_tok in ((3, 1000), (10, 1000), (3, 32 * 512)):
            eng_gap = mon.MonitorEngine(model_slug=None, window_s=win_s, poll_interval_s=0.5, swap_probe_fn=lambda: None)
            gap_rates: list[float] = []
            # t=0.0..1.0: finished-soon stream(s) sit at batch_tok, surviving stream decodes at 30 tok/s (+15/tick)
            seq = [
                (0.0, 2, batch_tok + 0, 0),
                (0.5, 2, batch_tok + 15, 0),
                (1.0, 2, batch_tok + 30, 0),
                # t=1.5: finish-gap scrape! gen_running drops by batch_tok before gen_total is credited
                (1.5, 1, 45, 0),
                # t=2.0: HTTP defer credits gen_total += batch_tok while surviving stream emits +15
                (2.0, 1, 60, batch_tok),
                (2.5, 1, 75, batch_tok),
                (3.0, 1, 90, batch_tok),
                (3.5, 1, 105, batch_tok),
                (4.0, 1, 120, batch_tok),
                (4.5, 1, 135, batch_tok),
            ]
            for t_m, running_reqs, gen_run, gen_tot in seq:
                mm = {
                    "requests_running": float(running_reqs),
                    "requests_waiting": 0.0,
                    "gen_running": float(gen_run),
                    "gen_total": float(gen_tot),
                }
                fr = eng_gap.ingest(now_mono=t_m, stats=st, stats_ok=True, health={"status": "ok"}, api_ok=True, metrics=mm, workers={})
                if t_m >= 2.0:
                    gap_rates.append(fr.tok_s or 0.0)
            self.assertTrue(
                all(20.0 <= r <= 40.0 for r in gap_rates),
                f"finish-gap double-count regression (win={win_s}s, batch={batch_tok}): {gap_rates}",
            )

        # 1d. Source error details surface "invalid json" and "resp too large" (and not dead "bad json").
        eng_err = mon.MonitorEngine(model_slug=None, window_s=3, poll_interval_s=0.5, swap_probe_fn=lambda: None)
        f_inv = eng_err.ingest(now_mono=1.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, stats_err="invalid json")
        self.assertEqual([s.detail for s in f_inv.sources if s.name == "stats"][0], "invalid json")
        f_big = eng_err.ingest(now_mono=2.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={}, stats_err="response too large")
        self.assertEqual([s.detail for s in f_big.sources if s.name == "stats"][0], "resp too large")

        # 2. Strict active stats payload validation rejects stubs, empty dicts, error JSON, and ok=0 overflow bodies.
        for bad_payload in (
            None,
            {},
            {"ok": 0},
            {"error": "forbidden_host"},
            {"active": 0},
            {"stats_schema": 1, "active": False},
            {"stats_schema": 1, "active": 0},
            {"stats_schema": 1, "ok": 0, "local_layers": 20},
        ):
            self.assertFalse(mon._is_active_stats_payload(bad_payload), f"should reject {bad_payload!r}")
        self.assertTrue(mon._is_active_stats_payload(st))
        self.assertTrue(mon._is_active_stats_payload({"stats_schema": 1, "afd_steps": 12}))

        # 3. Fallback to :api_port/afd_stats returning inactive stub must NOT report stats ok,
        #    and an HTTP 403 from the primary stats sidecar is surfaced in sources detail.
        class _StubCoord(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                elif self.path == "/afd_stats":
                    body = b'{"stats_schema":1,"active":false}'
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        class _ForbidStats(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = b'{"error":"forbidden_host"}\n'
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        httpd = HTTPServer(("127.0.0.1", 0), _StubCoord)
        forbid_srv = HTTPServer(("127.0.0.1", 0), _ForbidStats)
        api_port = httpd.server_address[1]
        forbid_port = forbid_srv.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th2 = threading.Thread(target=forbid_srv.serve_forever, daemon=True)
        th.start()
        th2.start()
        try:
            args_ns = SimpleNamespace(
                replay=None,
                render_svg=None,
                json=True,
                once=True,
                model=None,
                coordinator="127.0.0.1",
                port=api_port,
                stats_port=None,
                api_key="",
                token="",
                worker=[],
                window=3,
                interval=0.5,
                width=94,
                height=None,
                color="none",
                theme="dark",
                ply_mode="solid",
                local_swap_guard="off",
            )
            res = mon.run_monitor_cmd(args_ns)
            stats_src = [s for s in res["sources"] if s["name"] == "stats"][0]
            self.assertFalse(stats_src["ok"], "inactive :api_port/afd_stats stub must not mark stats ok")

            args_403 = SimpleNamespace(**{**vars(args_ns), "stats_port": forbid_port})
            res_403 = mon.run_monitor_cmd(args_403)
            stats_src_403 = [s for s in res_403["sources"] if s["name"] == "stats"][0]
            self.assertFalse(stats_src_403["ok"])
            self.assertEqual(stats_src_403["detail"], "HTTP 403")
        finally:
            httpd.shutdown()
            httpd.server_close()
            forbid_srv.shutdown()
            forbid_srv.server_close()
            th.join(timeout=1.0)
            th2.join(timeout=1.0)

        # 4. serve_cmd exports AFD_STATS_BIND_LAN=0 for loopback --host even with an API key,
        #    and AFD_STATS_BIND_LAN=1 only when --host is non-loopback and API key is configured.
        import os
        import shutil
        import subprocess
        from cli import serve_cmd

        def _fake_gpu() -> dict[str, Any]:
            return {
                "driver_ok": True,
                "gpus": 2,
                "names": ["RTX PRO 6000", "RTX PRO 6000"],
                "arch": "sm_120",
                "total_vram_gib": 192.0,
                "link_gbps": 10.0,
            }

        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)
            (wdir / "config.json").write_text('{"model_type":"deepseek_v41"}', encoding="utf-8")
            from cli.catalog import Catalog as _Catalog
            _rev = _Catalog.load().get_model("deepseek-v41-flash").get("upstream_revision")
            if _rev:
                (wdir / ".hybridafd_revision.json").write_text(
                    json.dumps({"model": "deepseek-v41-flash", "upstream_revision": _rev}),
                    encoding="utf-8",
                )
            for stub in (
                "model-top.safetensors",
                "model-upper-nonrouted.safetensors",
                "model-layer-00.safetensors",
                "model-layer-19.safetensors",
                "engram-token-map.bin",
                "engram-l1-r0of1.bin",
                "engram-l14-r0of1.bin",
            ):
                (wdir / stub).write_bytes(b"")
            fake_bin = wdir / "hybridafd-dsv41-server"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            base_serve_kw = dict(
                model="deepseek-v41-flash",
                weights=str(wdir),
                worker="127.0.0.1:29950",
                port=28130,
                stats_port=None,
                api_key="test-key",
                token="test-tok",
                unsafe_no_auth=False,
                skip_worker_probe=True,
                dry_run=True,
                strict=False,
                binary=str(fake_bin),
                gpus=2,
                local_layers=20,
                link_topology="single_10gbe",
                worker_peer1=None,
                nic0_iface=None,
                nic0_src_ip=None,
                nic1_iface=None,
                nic1_src_ip=None,
                dspark_block=7,
                dspark_policy="adaptive",
                dspark_min_k=1,
                engram_offload="auto",
                drafter=None,
                context=None,
                parallel=None,
                tp_rank=None,
                tp_master=None,
                tp_port=29970,
                json=True,
            )
            for lo_host in ("127.0.0.1", "LOCALHOST", "localhost.", "[::1]"):
                res_lo = serve_cmd.run_serve_cmd(SimpleNamespace(host=lo_host, **base_serve_kw), gpu_probe_fn=_fake_gpu)
                self.assertEqual(res_lo["env"]["AFD_STATS_BIND_LAN"], "0", f"expected loopback for {lo_host!r}")
            res_lan = serve_cmd.run_serve_cmd(SimpleNamespace(host="0.0.0.0", **base_serve_kw), gpu_probe_fn=_fake_gpu)
            self.assertEqual(res_lan["env"]["AFD_STATS_BIND_LAN"], "1")

            # Verify docker/entrypoint.sh mirrors the exact same LAN bind policy (loopback=0, non-loopback+key=1, non-loopback no key=0).
            ep = REPO_ROOT / "docker" / "entrypoint.sh"
            for bind_host, api_k, exp_lan in (
                ("127.0.0.1", "test-key", "0"),
                ("localhost", "test-key", "0"),
                ("LOCALHOST", "test-key", "0"),
                ("localhost.", "test-key", "0"),
                ("[::1]", "test-key", "0"),
                ("0.0.0.0", "", "0"),
                ("0.0.0.0", "test-key", "1"),
            ):
                ep_probe = subprocess.run(
                    [
                        "bash",
                        "-c",
                        (
                            'ep_file="$1"; '
                            f'set -- serve /models --host {bind_host} --port 28130; '
                            'eval "$(sed -n \'/^# Opt into LAN sidecar binding/,/^fi$/p\' "$ep_file")"; '
                            'printf "%s" "${AFD_STATS_BIND_LAN:-unset}"'
                        ),
                        "_",
                        str(ep),
                    ],
                    env={"PATH": os.environ.get("PATH", ""), "HYBRIDAFD_API_KEY": api_k},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(ep_probe.returncode, 0, ep_probe.stderr)
                self.assertEqual(ep_probe.stdout, exp_lan, f"entrypoint mismatch for host={bind_host} key={bool(api_k)}")

        # 5. Behavioural Zig unit tests for sidecar HTTP header/Host/Origin/LAN-bind guards.
        if shutil.which("zig"):
            zt = subprocess.run(
                ["zig", "test", "-lc", str(REPO_ROOT / "coordinators" / "common" / "stats_http.zig")],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(zt.returncode, 0, f"zig test stats_http.zig failed:\n{zt.stderr}")

    def test_peak_helper_reads_nested_opt_in_c1_pooled(self) -> None:
        doc = {
            "metrics": {
                "c1": {"pooled_tok_s": 95.0},
                "opt_in_drafter": {"c1": {"pooled_tok_s": 188.5}},
            }
        }
        self.assertAlmostEqual(mon._receipt_peak_agg_tok_s(doc), 188.5, places=2)

    def test_uncensored_v2_telemetry_and_recv_blocked_unwind_guard(self) -> None:
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=1, swap_probe_fn=lambda: None)
        health = {"live": {"decode_tokens_per_second": 110.0}, "connections": 1, "waiting": 0}
        st0 = {
            "ok": 1, "stats_schema": 2, "telemetry_version": 2,
            "schedule_family": "staggered_2mb_cabi",
            "local_layers": 20, "max_slots": 16,
            "prefill_calls": 1, "window_calls": 100, "window_rows": 1000, "pingpong_calls": 100,
            "us_l0_to_k": 1_000_000, "us_rtx_upper_only": 500_000, "us_coord_shared_expert": 120_000,
            "us_upper_total": 2_000_000, "us_mac_gpu": 2_000_000, "us_mac_wall": 2_500_000,
            "us_wire_rtt": 3_000_000, "us_recv_blocked": 1_600_000,
            "us_lm_head": 100_000, "us_dspark": 200_000, "us_overlap_saved": 1_120_000,
            "wire_bytes_tx": 1_000_000, "wire_bytes_rx": 1_000_000,
            "worker_info": {
                "mac_wired_gib": 128.0, "swap_used_mb": 0.0, "low_power_mode": False,
                "wired_limit_mb": 0, "tuning_sha256": "deadbeef",
                "avg_queue_wait_us": 14.5, "avg_inflight_rpcs": 1.8, "rdma_rtt_us": 36.25,
            },
        }
        eng.ingest(now_mono=1.0, stats=st0, stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        st1 = dict(
            st0,
            window_calls=110, window_rows=1100, pingpong_calls=110,
            us_l0_to_k=1_100_000, us_rtx_upper_only=550_000, us_coord_shared_expert=135_000,
            us_upper_total=2_200_000, us_mac_gpu=2_200_000, us_mac_wall=2_750_000,
            us_wire_rtt=3_300_000, us_recv_blocked=1_760_000,
            us_lm_head=110_000, us_dspark=220_000, us_overlap_saved=1_235_000,
            wire_bytes_tx=1_100_000, wire_bytes_rx=1_100_000,
        )
        f1 = eng.ingest(now_mono=2.0, stats=st1, stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        self.assertEqual(f1.schedule_family, "staggered_2mb_cabi")
        self.assertEqual(f1.telemetry_version, 2)
        self.assertAlmostEqual(f1.coord_shared_expert_ms or 0.0, 1.5, places=4)
        # 160_000 us / (10 windows * 1000) = 16 ms / 40 RPCs = 0.4 ms/RPC
        self.assertAlmostEqual(f1.rpc_recv_blocked_ms or 0.0, 0.4, places=4)
        self.assertAlmostEqual(f1.mac_avg_queue_wait_us or 0.0, 14.5, places=4)
        self.assertAlmostEqual(f1.mac_avg_inflight_rpcs or 0.0, 1.8, places=4)
        self.assertAlmostEqual(f1.mac_rdma_rtt_us or 0.0, 36.25, places=4)

        # Mid-prefill spike in us_recv_blocked followed by unwind back to post-decode baseline
        # must NOT trip false reset, must hold clean rpc_recv_blocked_ms during spike, and recover cleanly after unwind
        st_pf = dict(
            st1,
            prefill_calls=2, window_calls=115, window_rows=1150, pingpong_calls=115,
            us_l0_to_k=1_150_000, us_rtx_upper_only=575_000, us_coord_shared_expert=142_500,
            us_upper_total=2_300_000, us_mac_gpu=2_300_000, us_mac_wall=2_875_000,
            us_wire_rtt=3_450_000, us_recv_blocked=2_900_000,
            us_lm_head=115_000, us_dspark=230_000, us_overlap_saved=1_292_500,
        )
        f_pf = eng.ingest(now_mono=2.5, stats=st_pf, stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        self.assertAlmostEqual(f_pf.rpc_recv_blocked_ms or 0.0, f1.rpc_recv_blocked_ms or 0.0, places=4)

        st_unwound = dict(
            st1,
            prefill_calls=2, window_calls=120, window_rows=1200, pingpong_calls=120,
            us_l0_to_k=1_200_000, us_rtx_upper_only=600_000, us_coord_shared_expert=150_000,
            us_upper_total=2_400_000, us_mac_gpu=2_400_000, us_mac_wall=3_000_000,
            us_wire_rtt=3_600_000, us_recv_blocked=1_920_000,
            us_lm_head=120_000, us_dspark=240_000, us_overlap_saved=1_350_000,
        )
        self.assertFalse(mon._stats_reset_detected(st_pf, st_unwound))
        f_unwound = eng.ingest(now_mono=3.0, stats=st_unwound, stats_ok=True, health=health, api_ok=True, metrics=None, workers={})
        self.assertAlmostEqual(f_unwound.rpc_recv_blocked_ms or 0.0, 0.4, places=4)

        # Thin standard Zig payload exposes avg_decode_recv_blocked_us and schedule_family
        eng_std = mon.MonitorEngine(model_slug="minimax-m3-nvfp4", window_s=1, swap_probe_fn=lambda: None)
        f_std = eng_std.ingest(
            now_mono=1.0,
            stats={
                "stats_schema": 1, "telemetry_version": 2, "schedule_family": "two_lane_intra_layer",
                "active": True, "local_layers": 27, "remote_layers": 33,
                "avg_decode_wire_rtt_us": 520.0, "avg_decode_recv_blocked_us": 310.0,
                "avg_decode_mac_gpu_us": 280.0,
            },
            stats_ok=True, health=health, api_ok=True, metrics=None, workers={}, once_mode=True,
        )
        self.assertEqual(f_std.schedule_family, "two_lane_intra_layer")
        self.assertEqual(f_std.telemetry_version, 2)
        self.assertAlmostEqual(f_std.rpc_recv_blocked_ms or 0.0, 0.31, places=4)


if __name__ == "__main__":
    unittest.main()
