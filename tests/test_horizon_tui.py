# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for PR UX-1: Shared FabricTune Horizon TUI (`cli/horizon_tui.py`),
`monitor` 4-view integration, `plan` L1 Horizon integration, and `PR UX-2` phase readiness.
"""
from __future__ import annotations

import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cli.horizon_tui as ht  # noqa: E402
import cli.monitor_cmd as mon  # noqa: E402
import cli.palette as pal  # noqa: E402
import cli.plan_cmd as plan_cmd  # noqa: E402
from cli.errors import HybridAFDError  # noqa: E402
from cli.main import build_parser, help_json_payload, main as cli_main  # noqa: E402

HERO_RECEIPT = REPO_ROOT / "benchmarks" / "receipts" / "workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json"


class _FakeTTY(io.StringIO):
    def __init__(self, tty_flag: bool = True) -> None:
        super().__init__()
        self._tty = tty_flag

    def isatty(self) -> bool:
        return self._tty


def _steady_tape(
    n: int = 60,
    *,
    tok_s: float = 130.6,
    acc: float = 3.8,
    l0: float = 9.2,
    up: float = 4.3,
    wt: float = 12.6,
    lm: float = 3.0,
    hid: float = 9.1,
) -> list[ht.TapePollSample]:
    return [
        ht.TapePollSample(
            timestamp=i * 0.5,
            tok_s=tok_s + ((i % 3) - 1) * 1.2,
            accepted=acc,
            l0_ms=l0,
            rtx_upper_ms=up,
            exposed_wait_ms=wt,
            lm_dspark_ms=lm,
            hidden_ms=hid,
            wire_gbps=0.42,
            rpc_rtt_ms=0.74,
            active_slots=1,
            answered=True,
            worker_ok=True,
        )
        for i in range(n)
    ]


def _base_monitor_state(
    tape: list[ht.TapePollSample],
    *,
    lock: ht.MonitorLockBaseline | None = None,
    stalled: bool = False,
    last_age: float | None = 0.2,
    stall_detail: str = "",
    activity_badge: str = "DECODE",
    tok_s: float = 130.6,
    prefill_tok_s: float | None = None,
    prefill_busy_pct: float = 0.0,
) -> ht.HorizonMonitorState:
    return ht.HorizonMonitorState(
        model="deepseek-v41-flash",
        rig_label="2× RTX PRO 6000 + 2× M5 Ultra",
        mode="live",
        state="ACTIVE",
        activity_badge=activity_badge,
        active_slots=1,
        max_slots=16,
        waiting_slots=0,
        tok_s=tok_s,
        prefill_tok_s=prefill_tok_s,
        prefill_busy_pct=prefill_busy_pct,
        window_label="3s avg",
        window_s=3,
        poll_interval_s=0.5,
        drafter="DSpark-7",
        dspark_avg_accepted=3.8,
        dspark_target_k=7,
        tape=tape,
        lock=lock,
        step=ht.StepWaterfallData(
            k=20,
            total_layers=40,
            l0_ms=9.2,
            upper_ms=4.3,
            wait_ms=12.6,
            lm_ms=3.0,
            hidden_ms=9.1,
            mac_wall_ms=21.7,
            hidden_pct=41.9,
            speedup_x=1.31,
            drafter="DSpark-7",
        ),
        guards=[
            ([("swap ", "INK3"), ("0.00 MB", "INK2")], False),
            ([("reserve ", "INK3"), ("0 overflows", "INK2")], False),
        ],
        sources=[("stats", True, "2Hz"), ("api", True, ""), ("r0", True, ""), ("r1", not stalled, "")],
        last_datum_age_s=last_age,
        stalled=stalled,
        stall_detail=stall_detail,
    )


class TestHorizonMonitorViews(unittest.TestCase):
    """Verify exact 96×22 geometry, right-hero pinning (Caveat 2a), and monitor scenarios."""

    def test_all_four_views_exact_96x22_and_pinned_right_hero(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        lock = ht.MonitorLockBaseline(
            tok_s=209.6,
            tol_frac=0.12,
            expected_accept=2.3,
            expected_step_ms=56.1,
            expected_wait_ms=23.6,
            digest="9f4c…e81a",
            source="lock",
            label="L3 verified",
            concurrency_label="C=8",
        )
        big = ht._big_rows("392.7")
        expected_hero_col = 96 - 1 - len(big[0])

        for view in ht.VIEW_MODES:
            txt_plain = mon.render_monitor_text(frame, width=96, height=22, color_mode="none", view=view, lock=lock)
            lines = txt_plain.splitlines()
            self.assertEqual(len(lines), 22, f"view={view} expected 22 rows, got {len(lines)}")
            self.assertTrue(all(len(ln) <= 96 for ln in lines), f"view={view} exceeded 96 cols")
            self.assertNotIn("\x1b[", txt_plain)
            # Caveat 2a: Big hero digits pinned to exact same right column across ALL 4 views!
            for r_off in range(3):
                row_glyph = big[r_off].rstrip()
                self.assertIn(row_glyph, lines[2 + r_off], f"view={view} missing big digit row {r_off}")
                self.assertEqual(
                    lines[2 + r_off].index(row_glyph),
                    expected_hero_col,
                    f"view={view} hero column shifted! expected {expected_hero_col}",
                )

            # ANSI truecolor also respects <= 96 visible width and zero background painting (except SGR 7 on delta)
            txt_tc = mon.render_monitor_text(frame, width=96, height=22, color_mode="truecolor", view=view, lock=lock)
            tc_lines = txt_tc.splitlines()
            self.assertEqual(len(tc_lines), 22)
            self.assertTrue(all(ht._vis_len(ln) <= 96 for ln in tc_lines), f"view={view} ANSI width overflow")
            self.assertNotIn("48;", txt_tc)

            if view in ht.TAPE_VIEWS:
                cv = ht.layout_monitor_tape_canvas(mon.monitor_state_from_frame(frame, lock=lock), view=view, width=96, height=22)
                audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
                self.assertTrue(audit["ok"], f"view={view} audit failed: {audit['issues']}")
                self.assertIn(audit["blank_rows"], (4, 5), f"view={view} blank_rows={audit['blank_rows']}")

    def test_steady_decode_quiet_monochrome_vs_spectrum_hues_vs_delta_sgr7(self) -> None:
        lock = ht.MonitorLockBaseline(
            tok_s=130.6,
            tol_frac=0.30,
            expected_accept=3.8,
            expected_step_ms=29.1,
            expected_wait_ms=12.6,
            digest="9f4c…e81a",
            source="lock",
            label="L3 verified",
            concurrency_label="C=1",
        )
        tape = _steady_tape(60, tok_s=130.6)
        # Drop last 6 polls slightly below lock (still inside ±30% band) to exercise delta hanging SGR 7 bars
        for i in range(54, 60):
            tape[i] = dataclasses.replace(tape[i], tok_s=118.0)
        st = _base_monitor_state(tape, lock=lock, tok_s=128.0)

        quiet_tc = ht.render_frame(st, view="quiet", width=96, height=22, color_mode="truecolor")
        spec_tc = ht.render_frame(st, view="spectrum", width=96, height=22, color_mode="truecolor")
        delta_tc = ht.render_frame(st, view="delta", width=96, height=22, color_mode="truecolor")

        # Healthy steady decode must NEVER display `last sample`
        for out in (quiet_tc, spec_tc, delta_tc):
            self.assertNotIn("last sample", ht.ANSI_RE.sub("", out))

        # Quiet Merge stays monochrome on rows 2..4 inside lock band (no CUDA_0 / METAL_0 crest on curve rows)
        cr, cg, cb = pal.TUI_DARK_TOKENS["CUDA_0"].rgb
        mr, mg, mb = pal.TUI_DARK_TOKENS["METAL_0"].rgb
        quiet_curve_rows = "\n".join(quiet_tc.splitlines()[2:5])
        spec_curve_rows = "\n".join(spec_tc.splitlines()[2:5])
        self.assertNotIn(f"38;2;{cr};{cg};{cb}", quiet_curve_rows)
        self.assertNotIn(f"38;2;{mr};{mg};{mb}", quiet_curve_rows)
        self.assertIn(f"38;2;{cr};{cg};{cb}", spec_curve_rows)

        # Delta Air uses SGR 7 (`\x1b[7;`) for hanging bars below baseline on row 4
        delta_row4 = delta_tc.splitlines()[4]
        self.assertIn("\x1b[7;", delta_row4)
        self.assertIn("9f4c…e81a", ht.ANSI_RE.sub("", delta_tc))
        self.assertIn("vs lock", ht.ANSI_RE.sub("", delta_tc))

    def test_prefill_dip_cyan_explained(self) -> None:
        lock = ht.MonitorLockBaseline(
            tok_s=262.5,
            tol_frac=0.12,
            expected_accept=2.4,
            expected_step_ms=77.4,
            expected_wait_ms=32.8,
            digest="9f4c…e81a",
            source="lock",
            label="L3 verified",
            concurrency_label="C=16",
        )
        tape = _steady_tape(60, tok_s=262.5, acc=2.4, l0=25.1, up=11.5, wt=32.8, lm=8.0, hid=24.0)
        # Inject an 8K prefill burst causing a decode dip explained by prefill sharing (CYAN)
        for i in range(48, 60):
            tape[i] = ht.TapePollSample(
                timestamp=i * 0.5,
                tok_s=175.0,
                prefill_tok_s=2400.0,
                prefill_busy_pct=68.0,
                prefill_cuda_pct=41.0,
                prefill_mac_pct=27.0,
                accepted=2.4,
                l0_ms=28.0,
                rtx_upper_ms=13.0,
                exposed_wait_ms=82.0,
                lm_dspark_ms=8.1,
                hidden_ms=22.0,
                wire_gbps=11.8,
                rpc_rtt_ms=4.5,
                active_slots=16,
                answered=True,
                worker_ok=True,
            )
        st = _base_monitor_state(
            tape,
            lock=lock,
            activity_badge="MIXED",
            tok_s=175.0,
            prefill_tok_s=2400.0,
            prefill_busy_pct=68.0,
        )
        cyr, cyg, cyb = pal.TUI_DARK_TOKENS["CYAN"].rgb
        for view in ("quiet", "spectrum", "delta"):
            tc = ht.render_frame(st, view=view, width=96, height=22, color_mode="truecolor")
            plain = ht.ANSI_RE.sub("", tc)
            self.assertEqual(len(plain.splitlines()), 22)
            # Cyan appears on the curve / delta rows because prefill sharing explains the dip!
            self.assertIn(f"38;2;{cyr};{cyg};{cyb}", "\n".join(tc.splitlines()[2:5]), f"view={view} missing cyan dip")
            if view in ("quiet", "spectrum"):
                self.assertIn("prefill sharing", plain)

    def test_answered_zero_dot_vs_missed_poll_blank_and_stall_age(self) -> None:
        lock = ht.MonitorLockBaseline(tok_s=130.6, tol_frac=0.30, digest="9f4c…e81a", source="lock", label="L3 verified")
        tape: list[ht.TapePollSample] = []
        # 0..19: answered 0 (idle -> must render '·' on row 4 in curve / row 3 in delta)
        for i in range(20):
            tape.append(ht.TapePollSample(timestamp=i * 0.5, tok_s=None, answered=True))
        # 20..39: active decode
        for i in range(20, 40):
            tape.append(ht.TapePollSample(timestamp=i * 0.5, tok_s=130.6, accepted=4.0, l0_ms=9.0, rtx_upper_ms=4.0, exposed_wait_ms=12.0, lm_dspark_ms=3.0, answered=True))
        # 40..59: missed/owed polls (Mac1 silent -> must render BLANK, NOT '·'!)
        for i in range(40, 60):
            tape.append(ht.TapePollSample(timestamp=i * 0.5, tok_s=None, answered=False, worker_ok=False))

        st = _base_monitor_state(
            tape,
            lock=lock,
            stalled=True,
            last_age=10.5,
            stall_detail="R1 not answering",
            tok_s=0.0,
        )
        for view in ("quiet", "spectrum", "delta"):
            cv = ht.layout_monitor_tape_canvas(st, view=view, width=96, height=22)
            audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
            self.assertTrue(audit["ok"], f"view={view}: {audit['issues']}")
            plain = ht._canvas_to_ansi(cv, "none", "dark")
            # Stall age MUST appear on row 6
            self.assertIn("last sample 10.5 s ago", plain.splitlines()[6], f"view={view}")

            dot_row = 3 if view == "delta" else 4
            # Answered 0 slots (cols 10..29) MUST carry '·'
            for col in range(10, 30):
                self.assertIsNotNone(cv.rows[dot_row][col], f"view={view} col={col} expected answered-0 dot")
                self.assertEqual(cv.rows[dot_row][col][0], "·")
            # Missed/owed poll slots (cols 50..69) MUST be completely blank on curve & accept rows
            acc_row = 8 if view == "delta" else 7
            for col in range(50, 70):
                for r_chk in (2, 3, 4, acc_row):
                    if r_chk == 2 and view == "delta":
                        continue
                    self.assertIsNone(cv.rows[r_chk][col], f"view={view} r={r_chk} col={col} missed poll must be blank")

    def test_optional_lockfile_loading_vs_30s_median_fallback(self) -> None:
        tape = _steady_tape(60, tok_s=142.0)
        # 1. Median fallback (lock=None)
        st_med = _base_monitor_state(tape, lock=None, tok_s=142.0)
        plain_med_q = ht.render_frame(st_med, view="quiet", width=96, height=22, color_mode="none")
        plain_med_d = ht.render_frame(st_med, view="delta", width=96, height=22, color_mode="none")
        self.assertIn("med  ▔▔", plain_med_q)
        self.assertIn("30s median", plain_med_d)
        self.assertIn("vs med", plain_med_d)

        # 2. Explicit hybridafd.lock.json via load_monitor_lock_baseline
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / "hybridafd.lock.json"
            lock_p.write_text(
                json.dumps(
                    {
                        "schema": "hybridafd.placement_plan.v1",
                        "lock_digest": "9f4c1234abcd5678e81a",
                        "predicted_benchmark": {
                            "decode_c1": {
                                "speculative": {"tok_s": 130.6, "band_pct": 12.0},
                                "base": {"tok_s": 60.0, "band_pct": 12.0},
                            },
                            "prefill": [{"prompt_tokens": 8192, "cold_tok_s": 4200.0}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            loaded = ht.load_monitor_lock_baseline(lock_p)
            self.assertAlmostEqual(loaded.tok_s, 130.6, places=1)
            self.assertEqual(loaded.digest, "9f4c…e81a")
            self.assertEqual(loaded.source, "lock")
            self.assertAlmostEqual(loaded.prefill_tok_s or 0.0, 4200.0, places=1)

            st_lock = _base_monitor_state(tape, lock=loaded, tok_s=142.0)
            plain_lock_q = ht.render_frame(st_lock, view="quiet", width=96, height=22, color_mode="none")
            plain_lock_d = ht.render_frame(st_lock, view="delta", width=96, height=22, color_mode="none")
            self.assertIn("lock ▔▔", plain_lock_q)
            self.assertIn("9f4c…e81a", plain_lock_d)
            self.assertIn("vs lock", plain_lock_d)

        # Missing lockfile raises ERR_CONFIG_NOT_FOUND cleanly
        with self.assertRaises(HybridAFDError) as ctx:
            ht.load_monitor_lock_baseline("/nonexistent/hybridafd.lock.json")
        self.assertEqual(ctx.exception.code, "ERR_CONFIG_NOT_FOUND")

    def test_monitor_engine_60_slot_deque_and_prefill_split(self) -> None:
        eng = mon.MonitorEngine(model_slug="deepseek-v41-flash", window_s=3, swap_probe_fn=lambda: 0.0)
        st0 = {
            "stats_schema": 1,
            "local_layers": 20,
            "remote_layers": 20,
            "max_slots": 16,
            "window_calls": 100,
            "window_rows": 100,
            "pingpong_calls": 0,
            "us_l0_to_k": 900_000,
            "us_rtx_upper_only": 400_000,
            "us_upper_total": 1_600_000,
            "us_lm_head": 200_000,
            "us_dspark": 100_000,
            "us_overlap_saved": 800_000,
            "us_mac_wall": 2_000_000,
            "us_mac_gpu": 1_200_000,
            "us_wire_rtt": 1_500_000,
            "wire_bytes_tx": 10_000_000,
            "wire_bytes_rx": 10_000_000,
            "us_prefill_lower": 100_000,
            "us_prefill_upper_rtx": 50_000,
            "us_prefill_mac_rpc": 100_000,
            "dspark_block": 7,
            "dspark_avg_accepted": 3.7,
            "dspark_calls": 50,
        }
        eng.ingest(now_mono=10.0, stats=st0, stats_ok=True, health={"active_slots": 1, "live": {"decode_tokens_per_second": 128.0}}, api_ok=True, metrics=None, workers={})
        st1 = dict(st0)
        st1["window_calls"] += 15
        st1["window_rows"] += 15
        st1["us_l0_to_k"] += 135_000
        st1["us_rtx_upper_only"] += 60_000
        st1["us_upper_total"] += 240_000
        st1["us_lm_head"] += 30_000
        st1["us_dspark"] += 15_000
        st1["us_overlap_saved"] += 120_000
        st1["us_mac_wall"] += 300_000
        st1["us_prefill_lower"] += 180_000
        st1["us_prefill_upper_rtx"] += 60_000
        st1["us_prefill_mac_rpc"] += 160_000
        f1 = eng.ingest(
            now_mono=10.5,
            stats=st1,
            stats_ok=True,
            health={"active_slots": 1, "live": {"decode_tokens_per_second": 125.0, "prefill_tokens_per_second": 2400.0}},
            api_ok=True,
            metrics=None,
            workers={"r0": {"metal_active_bytes": 60 << 30, "metal_limit_bytes": 440 << 30}},
        )
        self.assertGreater(f1.prefill_busy_pct, 50.0)
        self.assertAlmostEqual(f1.prefill_cuda_pct + f1.prefill_mac_pct, f1.prefill_busy_pct, places=2)
        self.assertGreater(f1.prefill_cuda_pct, f1.prefill_mac_pct)
        self.assertEqual(len(f1.tape_samples), 2)
        self.assertTrue(f1.tape_samples[-1]["answered"])

        # Push >60 polls to verify 60-slot deque cap, ending with a missed poll (worker silent + stats down)
        for i in range(65):
            eng.ingest(now_mono=11.0 + i * 0.5, stats=st1, stats_ok=True, health={"active_slots": 0, "live": {"decode_tokens_per_second": 0.0}}, api_ok=True, metrics=None, workers={"r0": {"metal_active_bytes": 60 << 30}})
        f_stall = eng.ingest(now_mono=50.0, stats=None, stats_ok=False, health=None, api_ok=False, metrics=None, workers={"r0": {}})
        self.assertEqual(len(f_stall.tape_samples), 60)
        self.assertFalse(f_stall.tape_samples[-1]["answered"])
        self.assertTrue(f_stall.stalled)
        self.assertIsNotNone(f_stall.last_datum_age_s)

    def test_live_v_key_cycles_all_four_views_cleanly(self) -> None:
        self.assertEqual(ht.next_view("layers"), "spectrum")
        self.assertEqual(ht.next_view("spectrum"), "quiet")
        self.assertEqual(ht.next_view("quiet"), "delta")
        self.assertEqual(ht.next_view("delta"), "layers")

        # Exercise interactive replay loop with injected keypresses: v, v, v, v, q
        painted: list[str] = []

        class _MockSession:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.stop_requested = False
                self.resize_pending = False
                self._keys = iter(["v", "v", "v", "v", "q"])

            def __enter__(self) -> _MockSession:
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def paint(self, frame_str: str) -> None:
                painted.append(ht.ANSI_RE.sub("", frame_str))

            def read_key(self, timeout_s: float) -> str | None:
                return next(self._keys, "q")

        fake_tty = _FakeTTY(True)
        with (
            mock.patch.object(sys, "stdout", fake_tty),
            mock.patch.object(sys, "stdin", _FakeTTY(True)),
            mock.patch.object(mon, "_TerminalSession", _MockSession),
            mock.patch.object(mon, "_raw_terminal_size", return_value=(96, 22)),
            mock.patch.object(mon, "_detect_width", return_value=96),
            mock.patch.object(mon, "_detect_height", return_value=22),
            mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False),
        ):
            res = mon.run_monitor_cmd(
                SimpleNamespace(
                    replay=str(HERO_RECEIPT),
                    render_svg=None,
                    json=False,
                    once=False,
                    no_tui=False,
                    view=None,
                    lock=None,
                    window=3,
                    interval=0.5,
                    width=96,
                    height=22,
                    color="none",
                    theme="dark",
                    ply_mode="solid",
                )
            )
        self.assertTrue(res["ok"])
        # 5 frames painted: layers -> spectrum -> quiet -> delta -> layers
        self.assertEqual(len(painted), 5)
        self.assertEqual(painted[0], painted[4])
        # Verify each distinct view rendered cleanly at 22 rows with pinned right hero
        big0 = ht._big_rows("392.7")[0].rstrip()
        hero_cols = {p.splitlines()[2].index(big0) for p in painted}
        self.assertEqual(len(hero_cols), 1, f"Hero jumped across v key cycling: {hero_cols}")
        self.assertIn("GPU0", painted[0])
        self.assertIn("events", painted[1])
        self.assertIn("now", painted[2])
        self.assertIn("vs med", painted[3])

    def test_narrow_short_and_svg_exports(self) -> None:
        frame = mon.frame_from_receipt(HERO_RECEIPT)
        for w, h in ((72, 22), (80, 18), (96, 16), (104, 22)):
            for view in ht.VIEW_MODES:
                out = mon.render_monitor_text(frame, width=w, height=h, color_mode="none", view=view)
                lines = out.splitlines()
                self.assertEqual(len(lines), h, f"view={view} w={w} h={h}")
                self.assertTrue(all(len(ln) <= w for ln in lines), f"view={view} w={w} h={h}")

        small = ht.render_too_small(50, 10, color_mode="none")
        self.assertLessEqual(len(small.splitlines()), 10)
        self.assertTrue(all(len(ln) <= 50 for ln in small.splitlines()))

        for view in ht.VIEW_MODES:
            svg = mon.render_monitor_svg(frame, view=view)
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertLess(len(svg.encode("utf-8")), 25 * 1024)


class TestHorizonPlanL1Integration(unittest.TestCase):
    """Verify `./hybridafd plan` L1 Plan Horizon TUI across all 4 views + non-TTY/JSON purity."""

    def test_plan_l1_k_sweep_with_feasible_and_oom_across_all_4_views(self) -> None:
        args = build_parser().parse_args(
            ["plan", "--vram", "192", "--gpus", "2", "--mac-ram", "512", "--mac-count", "2", "--model", "deepseek-v41-flash"]
        )
        payload = plan_cmd.run_plan_cmd(args)
        l1_frame = plan_cmd.build_plan_l1_frame(payload)

        # Verify K=0..L sweep includes both feasible digits and OOM (`x`) candidates,
        # and uses real rising per-K physics (not a flat fallback or synthetic safetensors headers)
        syms = [c.sym for c in l1_frame.cols if c is not None]
        self.assertIn("x", syms, "Expected OOM 'x' candidates above VRAM cap in K=0..40 sweep")
        self.assertTrue(any(s.isdigit() for s in syms), "Expected feasible K digits in sweep")
        feasible_levels = [c.level for c in l1_frame.cols if c is not None and not c.over and c.has_datum]
        self.assertGreater(max(feasible_levels), min(feasible_levels), "Expected real varying per-K physics levels")
        self.assertEqual(l1_frame.zone.kind, "bars")
        self.assertIsNone(l1_frame.zone.step, "L1 plan must never fabricate a ms step waterfall")

        big0 = ht._big_rows(l1_frame.hero_text)[0].rstrip()
        hero_cols: set[int] = set()
        for view in ht.VIEW_MODES:
            cv = ht.layout_phase_canvas(l1_frame, view=view, width=96, height=22, mono=True)
            audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
            self.assertTrue(audit["ok"], f"L1 plan view={view} audit failed: {audit['issues']}")
            plain = ht._canvas_to_ansi(cv, "none", "dark")
            lines = plain.splitlines()
            self.assertEqual(len(lines), 22)
            self.assertTrue(all(len(ln) <= 96 for ln in lines))
            hero_cols.add(lines[2].index(big0))
            self.assertIn("L1 PLAN", lines[0])
            self.assertIn("memory", plain)
            self.assertIn("pred", plain)
            # P1-2 regressions: strictly zero fabricated headers, fake timestamps, or invented ms step waterfall
            for forbidden in ("safetensors", "-0.54", "−0.54", "serial", "actual", "hidden", "CUDA-bound", "Metal-bound"):
                self.assertNotIn(forbidden, plain, f"Fabricated token {forbidden!r} leaked into L1 plan view={view}")
            if view in ("quiet", "spectrum", "delta"):
                self.assertIn("x", plain)
                self.assertIn("K=0", plain)
                self.assertIn("K=40", plain)
                self.assertIn("split", plain)
            if view == "layers":
                self.assertIn("GPU0", plain)
                self.assertIn("Mac0", plain)
        self.assertEqual(len(hero_cols), 1, f"L1 Plan hero moved across views: {hero_cols}")

    def test_plan_standalone_mac_has_no_fabricated_rate_or_cuda_bound(self) -> None:
        """P1-2.1 regression: standalone Mac plan must never show 100.0 tok/s, ±18%, CUDA-bound, or fake GPU0."""
        args = build_parser().parse_args(
            ["plan", "--standalone", "mac", "--mac-ram", "512", "--model", "qwen4-35b-bf16"]
        )
        payload = plan_cmd.run_plan_cmd(args)
        l1_frame = plan_cmd.build_plan_l1_frame(payload)
        self.assertEqual(l1_frame.hero_text, "-.-")
        self.assertFalse(l1_frame.live_datum)

        for view in ht.VIEW_MODES:
            cv = ht.layout_phase_canvas(l1_frame, view=view, width=96, height=22, mono=True)
            audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
            self.assertTrue(audit["ok"], f"Standalone Mac view={view} audit failed: {audit['issues']}")
            plain = ht._canvas_to_ansi(cv, "none", "dark")
            for forbidden in ("100.0", "±18%", "CUDA-bound", "Metal-bound", "safetensors", "-0.54", "−0.54", "serial"):
                self.assertNotIn(forbidden, plain, f"Fabricated {forbidden!r} appeared on standalone Mac view={view}")
            self.assertIn("standalone", plain.lower())
            if view == "layers":
                self.assertIn("Mac0", plain)
                self.assertNotIn("GPU0", plain)

        tty_out = _FakeTTY(True)
        with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False):
            rendered_tty = plan_cmd.format_plan_interactive(payload, view="quiet", no_tui=False, stream=tty_out)
        clean_tty = ht.ANSI_RE.sub("", rendered_tty)
        self.assertNotIn("100.0", clean_tty)
        self.assertNotIn("CUDA-bound", clean_tty)
        self.assertIn("Mac Memory :", clean_tty)
        self.assertIn("Run on Apple Silicon Mac (standalone):", clean_tty)

    def test_plan_interactive_tty_preserves_full_human_details_with_all_quants(self) -> None:
        """P1-2.4 regression: interactive TTY plan preserves full format_plan_human details including --all-quants."""
        args = build_parser().parse_args(
            ["plan", "--vram", "96", "--mac-ram", "256", "--model", "auto", "--all-quants"]
        )
        payload = plan_cmd.run_plan_cmd(args)
        human_full = plan_cmd.format_plan_human(payload)
        tty_out = _FakeTTY(True)
        with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False):
            rendered_tty = plan_cmd.format_plan_interactive(payload, view="spectrum", no_tui=False, stream=tty_out)
        clean_tty = ht.ANSI_RE.sub("", rendered_tty)

        self.assertIn("L1 PLAN", clean_tty)
        for required_line in (
            "Hardware   :",
            "Split      :",
            "GPU Memory :",
            "Mac Memory :",
            "Throughput :",
            "Predicted  :",
            "Quality Tiers (sibling quants fitting this hardware):",
            "Run on Mac (worker):",
            "Run on Linux GPU host (coordinator):",
        ):
            self.assertIn(required_line, clean_tty, f"Interactive TTY plan dropped {required_line!r}")

        # Every detail line from format_plan_human (excluding only the redundant title line) must be present verbatim
        for ln in human_full.splitlines()[1:]:
            if ln.strip():
                self.assertIn(ln, clean_tty, f"Interactive TTY plan dropped human detail line: {ln!r}")

    def test_horizon_tui_absent_fallback_for_v010_staged_tree(self) -> None:
        """P1-1 regression: CLI plan, monitor (--once/--render-svg), tune, and --help-json work cleanly if cli.horizon_tui is absent."""
        import subprocess

        probe_code = (
            "import builtins, io, json, sys, tempfile\n"
            "from contextlib import redirect_stdout\n"
            "from pathlib import Path\n"
            "_real_import = builtins.__import__\n"
            "def _block_ht(name, globals=None, locals=None, fromlist=(), level=0):\n"
            "    if name == 'cli.horizon_tui' or name.startswith('cli.horizon_tui.'):\n"
            "        raise ImportError('simulated v0.1.0 export without cli/horizon_tui.py')\n"
            "    return _real_import(name, globals, locals, fromlist, level)\n"
            "builtins.__import__ = _block_ht\n"
            "from cli.main import main as cli_main\n"
            "from cli import monitor_cmd, plan_cmd, tune_cmd\n"
            "assert not monitor_cmd._HORIZON_TUI_AVAILABLE\n"
            "assert not plan_cmd._HORIZON_TUI_AVAILABLE\n"
            "assert tune_cmd.validate_view('layers') == 'layers'\n"
            "buf = io.StringIO()\n"
            "with redirect_stdout(buf):\n"
            "    assert cli_main(['--help-json']) == 0\n"
            "hj = json.loads(buf.getvalue())\n"
            "assert hj['horizon_views'] == ['quiet', 'spectrum', 'delta', 'layers']\n"
            "buf_p = io.StringIO()\n"
            "with redirect_stdout(buf_p):\n"
            "    assert cli_main(['plan', '--vram', '192', '--gpus', '2', '--mac-ram', '512', '--model', 'deepseek-v41-flash']) == 0\n"
            "assert 'HybridAFD Offline Plan' in buf_p.getvalue()\n"
            "buf_m = io.StringIO()\n"
            "with redirect_stdout(buf_m):\n"
            f"    assert cli_main(['monitor', '--replay', {str(HERO_RECEIPT)!r}, '--once', '--width', '96']) == 0\n"
            "assert 'HybridAFD' in buf_m.getvalue()\n"
            "with tempfile.TemporaryDirectory() as td:\n"
            "    svg_p = Path(td) / 'hero.svg'\n"
            f"    assert cli_main(['monitor', '--replay', {str(HERO_RECEIPT)!r}, '--render-svg', str(svg_p)]) == 0\n"
            "    svg_txt = svg_p.read_text(encoding='utf-8')\n"
            "    assert '<svg ' in svg_txt and '</svg>' in svg_txt\n"
            "print('V010_FALLBACK_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"v0.1.0 fallback failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("V010_FALLBACK_OK", proc.stdout)

    def test_plan_non_tty_json_and_no_tui_purity(self) -> None:
        # 1. Non-TTY piped stdout -> ZERO ANSI escapes, identical to format_plan_human
        buf_pipe = io.StringIO()
        with redirect_stdout(buf_pipe):
            rc = cli_main(["plan", "--vram", "192", "--gpus", "2", "--mac-ram", "512", "--model", "deepseek-v41-flash"])
        self.assertEqual(rc, 0)
        piped_txt = buf_pipe.getvalue()
        self.assertNotIn("\x1b[", piped_txt)
        self.assertIn("HybridAFD Offline Plan", piped_txt)

        # 2. `--json` -> 100% valid JSON, ZERO ANSI escapes
        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_j = cli_main(["plan", "--vram", "192", "--gpus", "2", "--mac-ram", "512", "--model", "deepseek-v41-flash", "--json"])
        self.assertEqual(rc_j, 0)
        raw_j = buf_json.getvalue()
        self.assertNotIn("\x1b[", raw_j)
        data = json.loads(raw_j)
        self.assertTrue(data["ok"])
        self.assertEqual(data["selected"]["model"], "deepseek-v41-flash")

        # 3. Interactive TTY -> renders Horizon L1 Plan + copy-paste commands
        tty_out = _FakeTTY(True)
        with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False):
            rendered_tty = plan_cmd.format_plan_interactive(data, view="spectrum", no_tui=False, stream=tty_out)
        self.assertIn("L1 PLAN", ht.ANSI_RE.sub("", rendered_tty))
        self.assertIn("Run on Linux GPU host", ht.ANSI_RE.sub("", rendered_tty))

        # 4. Interactive TTY with `--no-tui` -> plain text, ZERO ANSI escapes
        rendered_no_tui = plan_cmd.format_plan_interactive(data, view="spectrum", no_tui=True, stream=tty_out)
        self.assertNotIn("\x1b[", rendered_no_tui)
        self.assertEqual(rendered_no_tui, plan_cmd.format_plan_human(data))


class TestHorizonPhaseReadinessUX2(unittest.TestCase):
    """Verify `L2 Tune`, `L3 Verify` (Caveat 1a exact + fallback), and `✓ Lock` are PR UX-2 ready."""

    def test_l2_tune_abba_symbols_across_all_views(self) -> None:
        frame = ht.build_l2_tune_frame(
            model="deepseek-v41-flash",
            rig_label="2× RTX PRO 6000 + 2× M5 Ultra",
            kernel_name="gate_up b8",
            domain="M",
            incumbent_us=342.8,
            round_deltas_pct=[5.4, 4.9, 0.8, -2.1, 5.0, 5.3, 0.2, 5.1, -1.9, 5.2, 5.5, 5.0, 5.3, 5.2, 5.1],
            slow_compile_col=6,
            digest="4e1f…9a02",
            replay_ms=0.64,
            ledger=[("attn", "✓ +2.1%", "CUDA_0"), ("down", "KEEP INC", "WARN")],
        )
        syms = {c.sym for c in frame.cols if c is not None}
        for required_sym in ("▪", "=", "▫", "!"):
            self.assertIn(required_sym, syms, f"Missing L2 ABBA symbol {required_sym!r}")

        for view in ht.VIEW_MODES:
            cv = ht.layout_phase_canvas(frame, view=view, width=96, height=22, mono=True)
            audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
            self.assertTrue(audit["ok"], f"L2 view={view} audit failed: {audit['issues']}")
            plain = ht._canvas_to_ansi(cv, "none", "dark")
            self.assertIn("L2 TUNE", plain)
            self.assertIn("gate_up b8", plain)

    def test_l3_verify_load_caveat_1a_exact_bytes_and_active_bytes_fallback(self) -> None:
        # Path 1: Exact bytes_loaded / bytes_total streamed from hf_direct_loader.zig
        exact_ranks = [
            ht.LoadRankProgress(
                label="GPU0", kind="cuda", rank=0,
                bytes_loaded=int(62.4 * ht.GIB), bytes_total=int(93.2 * ht.GIB),
                elapsed_s=20.0,
            ),
            ht.LoadRankProgress(
                label="GPU1", kind="cuda", rank=1,
                bytes_loaded=int(61.0 * ht.GIB), bytes_total=int(93.0 * ht.GIB),
                elapsed_s=20.0,
            ),
            ht.LoadRankProgress(
                label="Mac0", kind="metal", rank=0,
                bytes_loaded=int(74.6 * ht.GIB), bytes_total=int(74.6 * ht.GIB),
                elapsed_s=13.6, done=True, done_s=13.6,
            ),
            ht.LoadRankProgress(
                label="Mac1", kind="metal", rank=1,
                bytes_loaded=int(74.6 * ht.GIB), bytes_total=int(74.6 * ht.GIB),
                elapsed_s=14.3, done=True, done_s=14.3,
            ),
        ]
        m0 = exact_ranks[0].resolved_metrics()
        self.assertTrue(m0["exact"])
        self.assertAlmostEqual(m0["gib_s"], 62.4 / 20.0, places=2)
        self.assertAlmostEqual(m0["gb_s"], (62.4 * ht.GIB / 1e9) / 20.0, places=2)
        self.assertIsNotNone(m0["eta_s"])

        f_exact = ht.build_l3_verify_frame(
            model="deepseek-v41-flash",
            rig_label="2× RTX PRO 6000 + 2× M5 Ultra",
            subphase="load",
            load_ranks=exact_ranks,
            shards_done=312,
            shards_total=412,
            elapsed_s=20.0,
        )
        for view in ht.VIEW_MODES:
            cv = ht.layout_phase_canvas(f_exact, view=view, width=96, height=22, mono=True)
            audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
            self.assertTrue(audit["ok"], f"L3 load exact view={view}: {audit['issues']}")
            plain = ht._canvas_to_ansi(cv, "none", "dark")
            self.assertIn("L3 VERIFY", plain)
            self.assertIn("exact bytes_loaded/bytes_total", plain)
            self.assertIn("3.1 GiB/s", plain)

        # Path 2: Fallback to live active_bytes (metal_active_bytes / gpu_vram_used_bytes) + elapsed_s
        fallback_ranks = [
            ht.LoadRankProgress(
                label="GPU0", kind="cuda", rank=0,
                bytes_loaded=None, bytes_total=None,
                active_bytes=int(48.0 * ht.GIB), cap_bytes=int(95.6 * ht.GIB),
                expected_gib=93.2, elapsed_s=16.0,
            ),
            ht.LoadRankProgress(
                label="Mac0", kind="metal", rank=0,
                bytes_loaded=None, bytes_total=None,
                active_bytes=int(50.0 * ht.GIB), cap_bytes=int(440.0 * ht.GIB),
                expected_gib=74.6, elapsed_s=16.0,
            ),
        ]
        mf = fallback_ranks[0].resolved_metrics()
        self.assertFalse(mf["exact"])
        self.assertAlmostEqual(mf["loaded_gib"], 48.0, places=1)
        self.assertAlmostEqual(mf["gib_s"], 3.0, places=2)

        f_fb = ht.build_l3_verify_frame(
            model="deepseek-v41-flash",
            rig_label="1× RTX PRO 6000 + 1× M5 Ultra",
            subphase="load",
            load_ranks=fallback_ranks,
            elapsed_s=16.0,
        )
        plain_fb = ht.render_frame(f_fb, view="quiet", width=96, height=22, color_mode="none")
        self.assertEqual(len(plain_fb.splitlines()), 22)
        self.assertIn("live active_bytes fallback", plain_fb)
        self.assertIn("3.0 GiB/s", plain_fb)

    def test_l3_shootout_and_lock_frames_across_all_views(self) -> None:
        f_shoot = ht.build_l3_verify_frame(
            model="deepseek-v41-flash",
            rig_label="2× RTX PRO 6000 + 2× M5 Ultra",
            subphase="shoot",
            predicted_tok_s=129.8,
            live_tok_s=130.6,
            selected_k=20,
            shoot_samples=[(18, 123.4), (20, 130.6), (22, 127.2)] * 5,
            shoot_medians={18: 123.4, 20: 130.6, 22: 127.2},
            round_idx=5,
            total_rounds=11,
        )
        f_lock = ht.build_l3_verify_frame(
            model="deepseek-v41-flash",
            rig_label="2× RTX PRO 6000 + 2× M5 Ultra",
            subphase="lock",
            predicted_tok_s=129.8,
            live_tok_s=130.6,
            selected_k=20,
            shoot_samples=[(20, 130.6)] * 6,
            lock_step=ht.StepWaterfallData(k=20, total_layers=40, l0_ms=2.5, upper_ms=1.1, wait_ms=3.3, lm_ms=0.8, hidden_ms=2.4),
        )
        for label, frm in (("shoot", f_shoot), ("lock", f_lock)):
            for view in ht.VIEW_MODES:
                cv = ht.layout_phase_canvas(frm, view=view, width=96, height=22, mono=True)
                audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
                self.assertTrue(audit["ok"], f"{label} view={view}: {audit['issues']}")


class TestSharedCLIFlagsAndJsonPurity(unittest.TestCase):
    """Verify `--view` & `--no-tui` registration across `plan`, `monitor`, `tune`, and `--help-json`."""

    def test_shared_flags_parse_across_plan_monitor_tune(self) -> None:
        p = build_parser()
        for view in ht.VIEW_MODES:
            a_plan = p.parse_args(["plan", "--vram", "192", "--gpus", "2", "--mac-ram", "512", "--view", view, "--no-tui"])
            self.assertEqual(a_plan.view, view)
            self.assertTrue(a_plan.no_tui)

            a_mon = p.parse_args(["monitor", "--replay", str(HERO_RECEIPT), "--view", view, "--no-tui", "--lock", "hybridafd.lock.json"])
            self.assertEqual(a_mon.view, view)
            self.assertTrue(a_mon.no_tui)
            self.assertEqual(a_mon.lock, "hybridafd.lock.json")

            a_tune = p.parse_args(["tune", "--verify-only", "--view", view, "--no-tui"])
            self.assertEqual(a_tune.view, view)
            self.assertTrue(a_tune.no_tui)

        hj = help_json_payload()
        self.assertEqual(hj["horizon_views"], list(ht.VIEW_MODES))

        # Locked D21 defaults: monitor -> layers, plan/tune -> spectrum, theme -> auto with dark fallback
        self.assertEqual(p.parse_args(["monitor", "--once"]).view, "layers")
        self.assertEqual(p.parse_args(["plan", "--list-presets"]).view, "spectrum")
        self.assertEqual(p.parse_args(["tune", "--verify-only"]).view, "spectrum")
        for sub_args in (["monitor", "--once"], ["plan", "--list-presets"], ["tune", "--verify-only"]):
            self.assertEqual(p.parse_args(sub_args).theme, "auto")
            for th in ("auto", "dark", "light", "adaptive"):
                self.assertEqual(p.parse_args([*sub_args, "--theme", th]).theme, th)
        from cli import palette as pal
        self.assertEqual(pal.detect_theme_with_confidence(_FakeTTY(True), {}, requested="adaptive", probe_osc11=False), ("adaptive", True))
        self.assertEqual(pal.detect_theme_with_confidence(_FakeTTY(True), {}, requested="light", probe_osc11=False), ("light", True))

    def test_cli_monitor_views_and_no_tui_zero_ansi(self) -> None:
        for view in ht.VIEW_MODES:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["monitor", "--replay", str(HERO_RECEIPT), "--once", "--view", view, "--width", "96", "--no-tui"])
            self.assertEqual(rc, 0)
            txt = buf.getvalue()
            self.assertNotIn("\x1b[", txt)
            self.assertEqual(len(txt.rstrip("\n").splitlines()), 22)

        buf_hj = io.StringIO()
        with redirect_stdout(buf_hj):
            rc_hj = cli_main(["--help-json"])
        self.assertEqual(rc_hj, 0)
        self.assertNotIn("\x1b[", buf_hj.getvalue())
        parsed_hj = json.loads(buf_hj.getvalue())
        self.assertEqual(parsed_hj["horizon_views"], list(ht.VIEW_MODES))


class TestUX2ProgressStreamingAndP2Regressions(unittest.TestCase):
    """PR UX-2 tests: live `--progress-jsonl` Popen+select streaming, L2/L3/Lock session, & UX-1 P2 closures."""

    def test_metal_and_cuda_runners_stream_progress_jsonl_without_deadlock(self) -> None:
        import stat
        import tools.cuda_tune_runner as cuda_runner
        import tools.tune_runner as metal_runner

        with tempfile.TemporaryDirectory() as td:
            # 1. Mock Metal driver emitting >128 KiB stdout JSON + live stderr JSONL progress events
            metal_drv = Path(td) / "mock_tune_metal.py"
            metal_drv.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "assert '--progress-jsonl' in sys.argv\n"
                "evts = [\n"
                "  {'event':'phase','stage':'pso_compile','quant':'bf16','kernel':'gate_up_glu','idx':1,'total':2,'compile_ms':312.5,'slow':True},\n"
                "  {'event':'abba_round','quant':'bf16','kernel':'gate_up b1','candidate':'sg2_rps2','round':1,'total_rounds':5,'inc_us':100.0,'cand_us':92.0,'outcome':'win','wins':1,'gate_wins':4},\n"
                "  {'event':'abba_round','quant':'bf16','kernel':'gate_up b1','candidate':'sg2_rps2','round':2,'total_rounds':5,'inc_us':100.0,'cand_us':99.4,'outcome':'floor','wins':1,'gate_wins':4},\n"
                "  {'event':'abba_round','quant':'bf16','kernel':'gate_up b1','candidate':'sg2_rps2','round':3,'total_rounds':5,'inc_us':100.0,'cand_us':103.5,'outcome':'loss','wins':1,'gate_wins':4},\n"
                "  {'event':'kernel_done','quant':'bf16','kernel':'gate_up b1','winner':'sg2_rps2','speedup_pct':6.2,'parity_0ulp_ok':True},\n"
                "]\n"
                "for e in evts:\n"
                "    sys.stderr.write(json.dumps(e) + '\\n')\n"
                "    sys.stderr.flush()\n"
                "pad = 'x' * 140000\n"
                "sys.stdout.write(json.dumps({'ok': True, 'pad': pad}))\n"
                "sys.stdout.flush()\n",
                encoding="utf-8",
            )
            metal_drv.chmod(metal_drv.stat().st_mode | stat.S_IXUSR)

            sess = ht.TuneHorizonSession(model="bf16-tune", rig_label="Apple M5 Ultra", domain="M", no_tui=True, total_rounds=5)
            seen_metal: list[dict[str, object]] = []

            def _cb_m(ev: dict[str, object]) -> None:
                seen_metal.append(ev)
                sess.handle_event(ev)

            out_m = metal_runner._run_driver_json([str(metal_drv), "--mode", "tune"], on_event=_cb_m)
            self.assertTrue(out_m["ok"])
            self.assertEqual(len(out_m["pad"]), 140000)
            self.assertEqual([e["event"] for e in seen_metal], ["phase", "abba_round", "abba_round", "abba_round", "kernel_done"])

            # Verify L2 Tune session renders all 4 symbols (▪/=/▫/!) and passes 96x22 audit across all 4 views
            frm_m = sess.build_current_frame()
            syms = {c.sym for c in frm_m.cols if c is not None}
            for sym in ("▪", "=", "▫"):
                self.assertIn(sym, syms, f"Missing symbol {sym!r} in streamed L2 frame")
            for view in ht.VIEW_MODES:
                cv = ht.layout_phase_canvas(frm_m, view=view, width=96, height=22, mono=True)
                audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
                self.assertTrue(audit["ok"], f"Streamed Metal L2 view={view}: {audit['issues']}")

            # 2. Mock CUDA driver emitting stderr JSONL progress + valid hybridafd.tuning.v1 JSON to --out
            cuda_drv = Path(td) / "mock_tune_cuda.py"
            cuda_drv.write_text(
                f"#!{sys.executable}\n"
                "import json, pathlib, sys\n"
                "assert '--progress-jsonl' in sys.argv\n"
                "out_p = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
                "for e in [\n"
                "  {'event':'phase','stage':'pso_compile','quant':'fp8','kernel':'fp8_decode b1','idx':2,'total':2,'compile_ms':0.0,'slow':False},\n"
                "  {'event':'abba_round','quant':'fp8','kernel':'fp8_decode b1','candidate':'nw=4,mt=1','round':1,'total_rounds':3,'inc_us':42.0,'cand_us':38.0,'outcome':'win','wins':1,'gate_wins':3},\n"
                "  {'event':'kernel_done','quant':'fp8','kernel':'fp8_decode b1','winner':'nw=4,mt=1','speedup_pct':10.5,'parity_0ulp_ok':True},\n"
                "]:\n"
                "    sys.stderr.write(json.dumps(e) + '\\n')\n"
                "    sys.stderr.flush()\n"
                "doc = {\n"
                "  'schema': 'hybridafd.tuning.v1',\n"
                "  'generated_at_utc': '2026-12-07T00:00:00Z',\n"
                "  'chip': 'NVIDIA RTX PRO 6000',\n"
                "  'chip_slug': 'sm_120',\n"
                "  'quant': 'mxfp4',\n"
                "  'gpu_footprint_mib': 128.0,\n"
                "  'memcpy_floor_gbps': 1580.0,\n"
                "  'zero_overhead_verified': True,\n"
                "  'shapes': {'qwen4_35b': {'hidden': 2048, 'inter': 512, 'topk': 8, 'num_experts': 256}},\n"
                "  'entries': [{\n"
                "    'shape': 'qwen4_35b', 'op': 'fp8_decode', 'batch': 1, 'n_uniq': 8, 'pairs': 8,\n"
                "    'cfg': {'nw': 4, 'mt': 1, 'sk': 1, 'stages': 2},\n"
                "    'baseline_us': 42.0, 'tuned_us': 38.0, 'speedup_vs_baseline': 1.105,\n"
                "    'parity_ok': True, 'max_ulp': 0, 'exact_bf16_pct': 100.0,\n"
                "  }],\n"
                "}\n"
                "out_p.write_text(json.dumps(doc), encoding='utf-8')\n",
                encoding="utf-8",
            )
            cuda_drv.chmod(cuda_drv.stat().st_mode | stat.S_IXUSR)

            seen_cuda: list[dict[str, object]] = []
            sess_c = ht.TuneHorizonSession(model="cuda-kernels", rig_label="RTX PRO 6000", domain="C", no_tui=True, total_rounds=3)

            def _cb_c(ev: dict[str, object]) -> None:
                seen_cuda.append(ev)
                sess_c.handle_event(ev)

            cuda_out = Path(td) / "sm_120_mxfp4.json"
            with mock.patch.object(cuda_runner, "detect_cuda_gpu", return_value={"gpu_name": "NVIDIA RTX PRO 6000", "compute_cap": "12.0", "arch_slug": "sm_120", "nvcc_arch": "sm_120a"}):
                cres = cuda_runner.run_cuda_tune(
                    arch="sm_120",
                    out_path=cuda_out,
                    driver_bin=cuda_drv,
                    interleaved_rounds=3,
                    on_event=_cb_c,
                )
            self.assertTrue(cres["ok"])
            self.assertTrue(cuda_out.is_file())
            self.assertEqual([e["event"] for e in seen_cuda], ["phase", "abba_round", "kernel_done"])
            frm_c = sess_c.build_current_frame()
            for view in ht.VIEW_MODES:
                cv = ht.layout_phase_canvas(frm_c, view=view, width=96, height=22, mono=True)
                audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
                self.assertTrue(audit["ok"], f"Streamed CUDA L2 view={view}: {audit['issues']}")

    def test_live_verify_full_streams_l3_load_shootout_and_lock_across_all_views(self) -> None:
        from cli.afd_adapter import AfdTopologyAdapter, build_offline_cluster_and_fabric, catalog_to_layer_graph, run_live_verify_full
        from cli.catalog import Catalog

        cat = Catalog.load()
        m = cat.get_model("deepseek-v41-flash")
        graph = catalog_to_layer_graph(m)
        cluster, fabric, _ = build_offline_cluster_and_fabric(
            vram_gib=96.0, mac_ram_gib=256.0, gpu_count=2, mac_count=2, gpu_arch="sm_120"
        )
        adapter = AfdTopologyAdapter()
        sess = ht.TuneHorizonSession(
            model="deepseek-v41-flash",
            rig_label="2× RTX PRO 6000 + 2× M5 Ultra",
            no_tui=True,
            predicted_tok_s=130.0,
            band_pct=12.0,
            selected_k=20,
            total_layers=40,
            gpus=2,
            macs=2,
            gpu_cap_gib=95.6,
            mac_cap_gib=215.0,
        )
        events: list[str] = []

        def _on_ev(ev: dict[str, object]) -> None:
            events.append(str(ev.get("event")))
            sess.handle_event(ev)

        def _probe(k: int, r_idx: int, env: dict[str, str]) -> dict[str, object]:
            return {
                "step_us": 7600.0 if k == 20 else 8200.0,
                "local_layers": k,
                "drafter_mode": "off",
                "swap_used_mb": 0.0,
                "gpu_vram_used_bytes": int(80 * ht.GIB),
                "metal_active_bytes": int(60 * ht.GIB),
            }

        res = run_live_verify_full(
            adapter=adapter,
            cluster=cluster,
            fabric=fabric,
            graph=graph,
            model_slug="deepseek-v41-flash",
            incumbent_k=20,
            worker_host="127.0.0.1",
            worker_port=29950,
            explicit_ks=[18, 20],
            rounds=11,
            steps=4,
            step_probe_fn=_probe,
            worker_info={"load_bytes_loaded": int(74.6 * ht.GIB), "load_bytes_total": int(74.6 * ht.GIB)},
            on_event=_on_ev,
        )
        self.assertTrue(res["ok"])
        self.assertIn("l3_load", events)
        self.assertIn("l3_shoot_round", events)
        self.assertEqual(events[-1], "l3_lock")
        # Exact bytes_loaded/bytes_total from worker_info was captured
        self.assertTrue(any(r.resolved_metrics()["exact"] for r in sess.load_ranks))

        # Verify L3 Lock frame passes 96x22 audit across all 4 views
        frm_lock = sess.build_current_frame()
        self.assertTrue(frm_lock.locked)
        for view in ht.VIEW_MODES:
            cv = ht.layout_phase_canvas(frm_lock, view=view, width=96, height=22, mono=True)
            audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
            self.assertTrue(audit["ok"], f"L3 Lock view={view}: {audit['issues']}")

        # Verify fallback active_bytes path when worker_info lacks load_bytes_total
        ranks_fb = ht.extract_l3_load_ranks({"gpu_vram_used_bytes": int(40 * ht.GIB), "metal_active_bytes": int(55 * ht.GIB)}, elapsed_s=10.0)
        self.assertEqual(len(ranks_fb), 2)
        self.assertTrue(all(r["bytes_total"] is None and r["active_bytes"] > 0 for r in ranks_fb))

    def test_tune_non_tty_json_and_no_tui_purity(self) -> None:
        # TuneHorizonSession must be inactive and emit ZERO ANSI on non-TTY, --no-tui, or --json
        for kwargs in (
            {"stream": _FakeTTY(False), "no_tui": False, "want_json": False},
            {"stream": _FakeTTY(True), "no_tui": True, "want_json": False},
            {"stream": _FakeTTY(True), "no_tui": False, "want_json": True},
        ):
            s = ht.TuneHorizonSession(model="bf16", rig_label="Mac", **kwargs)
            self.assertFalse(s.active)
            with s:
                s.handle_event({"event": "abba_round", "kernel": "gate_up b1", "round": 1, "total_rounds": 3, "inc_us": 100.0, "cand_us": 90.0})
            self.assertEqual(kwargs["stream"].getvalue(), "")

        # Verify --json output from tune stays pure JSON with zero ANSI
        fake_res = {"ok": True, "chip": "Apple M5 Ultra", "chip_slug": "apple_m5_ultra", "results": {}}
        buf = io.StringIO()
        with mock.patch("cli.main.run_tune_cmd", return_value=fake_res), redirect_stdout(buf):
            rc = cli_main(["tune", "--quant", "bf16", "--verify-only", "--json"])
        self.assertEqual(rc, 0)
        raw = buf.getvalue()
        self.assertNotIn("\x1b[", raw)
        self.assertTrue(json.loads(raw)["ok"])

    def test_ux1_p2_regressions_edge_cases_and_no_placeholders(self) -> None:
        # 1. Empty kernel_name must never raise IndexError & zero hardcoded placeholders in L2/L3
        f_l2 = ht.build_l2_tune_frame(
            model="test-model", rig_label="Mac", kernel_name="", incumbent_us=100.0,
            round_deltas_pct=[2.0, float("nan"), float("inf"), -3.0], total_rounds=7,
        )
        p_l2 = ht.render_frame(f_l2, view="quiet", width=96, height=22, color_mode="none")
        self.assertIn("N=7", p_l2)
        self.assertIn("4/7", p_l2)
        for bad in ("129.8", "N=15", "11/15", "86.8", "67.9", "4e1f…9a02", "9f4c…e81a"):
            self.assertNotIn(bad, p_l2)

        f_l3 = ht.build_l3_verify_frame(
            model="test-model", rig_label="Rig", subphase="shoot",
            selected_k=12, total_layers=32, shoot_samples=[(12, 85.0), (14, float("nan"))],
            round_idx=3, total_rounds=15,
        )
        p_l3 = ht.render_frame(f_l3, view="quiet", width=96, height=22, color_mode="none")
        self.assertIn("gate >= 11/15", p_l3)
        for bad in ("129.8", "9/11", "4e1f…9a02", "9f4c…e81a", "86.8", "67.9"):
            self.assertNotIn(bad, p_l3)

        # 2. Mono / NO_COLOR delta bar saturation glyph must NEVER render '█' on row 4 deep dip
        tape_dip = _steady_tape(60, tok_s=130.0)
        for i in range(50, 60):
            tape_dip[i] = dataclasses.replace(tape_dip[i], tok_s=20.0)  # deep negative residual -> f == 8
        st_dip = _base_monitor_state(tape_dip, tok_s=20.0, lock=ht.MonitorLockBaseline(tok_s=130.0, tol_frac=0.15))
        cv_mono = ht.layout_monitor_tape_canvas(st_dip, view="delta", width=96, height=22, mono=True)
        row4_tape = "".join(c[0] if c else " " for c in cv_mono.rows[4][10:70])
        self.assertIn("▼", row4_tape)
        self.assertNotIn("█", row4_tape)

        # 3. Non-finite NaN / inf telemetry in monitor tape never raises ValueError/OverflowError
        tape_nan = _steady_tape(10, tok_s=120.0) + [
            ht.TapePollSample(timestamp=6.0, tok_s=float("nan"), prefill_tok_s=float("inf"), prefill_busy_pct=float("nan"), accepted=float("nan"), answered=True),
            ht.TapePollSample(timestamp=6.5, tok_s=float("inf"), accepted=float("inf"), answered=True),
        ]
        st_nan = _base_monitor_state(tape_nan, tok_s=float("nan"))
        for view in ht.TAPE_VIEWS:
            out_nan = ht.render_frame(st_nan, view=view, width=96, height=22, color_mode="none")
            self.assertEqual(len(out_nan.splitlines()), 22)

        # 4. Short-pane height 16..22 hero row aligns across all 4 views
        frame_r = mon.frame_from_receipt(HERO_RECEIPT)
        big0 = ht._big_rows("392.7")[0].rstrip()
        for h in range(16, 23):
            hero_rows = {
                v: next((i for i, ln in enumerate(mon.render_monitor_text(frame_r, width=96, height=h, color_mode="none", view=v).splitlines()) if big0 in ln), None)
                for v in ht.VIEW_MODES
            }
            self.assertEqual(len(set(hero_rows.values())), 1, f"Hero row shifted at h={h}: {hero_rows}")

        # 5. Static L1 Plan drops interactive `q quit · p pause` & narrow <72 terminal falls back to plain human text
        args_p = build_parser().parse_args(["plan", "--vram", "192", "--gpus", "2", "--mac-ram", "512", "--model", "deepseek-v41-flash"])
        pl_doc = plan_cmd.run_plan_cmd(args_p)
        l1_plain = plan_cmd.render_plan_horizon(pl_doc, view="quiet", width=96, height=22, color_mode="none")
        self.assertNotIn("q quit", l1_plain)
        self.assertNotIn("p pause", l1_plain)
        self.assertIn("--view", l1_plain)

        tty_narrow = _FakeTTY(True)
        with (
            mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False),
            mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((60, 22))),
        ):
            narrow_out = plan_cmd.format_plan_interactive(pl_doc, view="quiet", no_tui=False, stream=tty_narrow)
        self.assertEqual(narrow_out, plan_cmd.format_plan_human(pl_doc))

        # 6. prefill_history shorter than sparkline right-aligns to newest slots
        short_pf_frame = dataclasses.replace(frame_r, sparkline=[100.0] * 10, prefill_history=[80.0, 90.0], tape_samples=[])
        st_pf = mon.monitor_state_from_frame(short_pf_frame)
        self.assertEqual(st_pf.tape[0].prefill_busy_pct, 0.0)
        self.assertEqual(st_pf.tape[-2].prefill_busy_pct, 80.0)
        self.assertEqual(st_pf.tape[-1].prefill_busy_pct, 90.0)

        # 6b. adapter.evaluate exception renders no-datum dot instead of hero fallback
        with mock.patch("cli.afd_adapter.AfdTopologyAdapter.evaluate", side_effect=RuntimeError("boom")):
            l1_err = plan_cmd.build_plan_l1_frame(pl_doc)
        feasible_cols = [c for c in l1_err.cols if c is not None and not c.over]
        self.assertTrue(feasible_cols and all(c.kind == "dot" and not c.has_datum for c in feasible_cols))

        # 6c. TuneHorizonSession live v-key view cycling (using an in-memory pipe fd)
        r_fd, w_fd = os.pipe()
        try:
            os.write(w_fd, b"vv")
            with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False):
                s_v = ht.TuneHorizonSession(model="bf16", rig_label="Mac", view="layers", stream=_FakeTTY(True), width=96, height=22, interactive_keys=False)
            self.assertTrue(s_v.active)
            s_v._stdin_fd = r_fd
            s_v.poll_keys()
            self.assertEqual(s_v.view, "quiet")
        finally:
            os.close(r_fd)
            os.close(w_fd)

        # 7. Exact byte-parity between monitor_cmd 0.1.0 fallback renderer and horizon_tui.py
        import subprocess
        ref_ansi = mon.render_monitor_text(frame_r, width=96, height=22, color_mode="truecolor", view="layers")
        ref_svg = mon.render_monitor_svg(frame_r, view="layers")
        probe = (
            "import builtins, json\n"
            "_real = builtins.__import__\n"
            "def _blk(n, g=None, l=None, f=(), lv=0):\n"
            "    if n == 'cli.horizon_tui' or n.startswith('cli.horizon_tui.'):\n"
            "        raise ImportError('v0.1.0 fallback')\n"
            "    return _real(n, g, l, f, lv)\n"
            "builtins.__import__ = _blk\n"
            "import cli.monitor_cmd as m\n"
            f"f = m.frame_from_receipt({str(HERO_RECEIPT)!r})\n"
            "print(json.dumps({'ansi': m.render_monitor_text(f, width=96, height=22, color_mode='truecolor', view='layers'), "
            "'svg': m.render_monitor_svg(f, view='layers')}))\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        fb = json.loads(proc.stdout)
        self.assertEqual(fb["ansi"], ref_ansi)
        self.assertEqual(fb["svg"], ref_svg)

    def test_p1_1_legacy_driver_without_progress_jsonl_retries_cleanly(self) -> None:
        import stat
        import subprocess
        import tempfile
        import tools.tune_runner as metal_runner

        with tempfile.TemporaryDirectory() as td:
            legacy_drv = Path(td) / "legacy_tune_metal.py"
            calls_log = Path(td) / "calls.txt"
            legacy_drv.write_text(
                f"#!{sys.executable}\n"
                "import json, pathlib, sys\n"
                f"with open({str(calls_log)!r}, 'a', encoding='utf-8') as f:\n"
                "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "if '--progress-jsonl' in sys.argv:\n"
                "    sys.stderr.write('Unknown argument: --progress-jsonl\\n')\n"
                "    sys.exit(2)\n"
                "print(json.dumps({'ok': True, 'legacy': True}))\n",
                encoding="utf-8",
            )
            legacy_drv.chmod(legacy_drv.stat().st_mode | stat.S_IXUSR)

            seen: list[dict[str, object]] = []
            out = metal_runner._run_driver_json([str(legacy_drv), "--mode", "tune"], on_event=seen.append)
            self.assertEqual(out, {"ok": True, "legacy": True})
            self.assertEqual(seen, [])
            invocations = [json.loads(ln) for ln in calls_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(invocations), 2)
            self.assertIn("--progress-jsonl", invocations[0])
            self.assertNotIn("--progress-jsonl", invocations[1])

            # Custom run_fn path retries ONCE and never loops infinitely if exit 2 persists
            fn_calls: list[list[str]] = []

            def _always_fail(cmd, **_kw):
                fn_calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 2, "", "Unknown argument: --progress-jsonl\n")

            proc_fail = metal_runner.run_streaming_subprocess(["drv", "--mode", "tune"], on_event=seen.append, run_fn=_always_fail)
            self.assertEqual(proc_fail.returncode, 2)
            self.assertEqual(len(fn_calls), 2)
            self.assertIn("--progress-jsonl", fn_calls[0])
            self.assertNotIn("--progress-jsonl", fn_calls[1])

    def test_p1_2_l3_load_honest_elapsed_ms_and_zero_fabricated_rate(self) -> None:
        from cli.afd_adapter import AfdTopologyAdapter, build_offline_cluster_and_fabric, catalog_to_layer_graph, run_live_verify_full
        from cli.catalog import Catalog

        cat = Catalog.load()
        m = cat.get_model("deepseek-v41-flash")
        graph = catalog_to_layer_graph(m)
        cluster, fabric, _ = build_offline_cluster_and_fabric(
            vram_gib=96.0, mac_ram_gib=256.0, gpu_count=2, mac_count=2, gpu_arch="sm_120"
        )
        adapter = AfdTopologyAdapter()
        b100 = int(100 * ht.GIB)

        def _probe(k: int, _r: int, _env: dict[str, str]) -> dict[str, object]:
            return {
                "step_us": 7600.0 if k == 20 else 8200.0,
                "local_layers": k,
                "drafter_mode": "off",
                "swap_used_mb": 0.0,
                "gpu_vram_used_bytes": int(80 * ht.GIB),
                "metal_active_bytes": b100,
            }

        # 1. Worker reports load_elapsed_ms=2500 -> exact 40.0 GiB/s and "in 2.5 s"
        load_evts_ok: list[dict[str, object]] = []
        sess_ok = ht.TuneHorizonSession(model="deepseek-v41-flash", rig_label="Rig", no_tui=True, selected_k=20, total_layers=40)

        def _cb_ok(ev: dict[str, object]) -> None:
            if ev.get("event") == "l3_load":
                load_evts_ok.append(ev)
                sess_ok.handle_event(ev)

        run_live_verify_full(
            adapter=adapter, cluster=cluster, fabric=fabric, graph=graph,
            model_slug="deepseek-v41-flash", incumbent_k=20,
            worker_host="127.0.0.1", worker_port=29950, explicit_ks=[18, 20],
            rounds=5, steps=2, step_probe_fn=_probe,
            worker_info={"load_bytes_loaded": b100, "load_bytes_total": b100, "load_elapsed_ms": 2500},
            on_event=_cb_ok,
        )
        self.assertEqual(len(load_evts_ok), 1)
        self.assertEqual(load_evts_ok[0]["elapsed_s"], 2.5)
        frm_ok = sess_ok.build_current_frame()
        plain_ok = ht.render_frame(frm_ok, view="quiet", width=96, height=22, color_mode="none")
        self.assertIn("40.0 GiB/s", plain_ok)
        self.assertIn("100.0 G in 2.5 s", plain_ok)

        # 2. Worker omits load_elapsed_ms (or reports 0) -> elapsed_s=None, ZERO fabricated GiB/s or "0.1 s"
        for wi_missing in (
            {"load_bytes_loaded": b100, "load_bytes_total": b100},
            {"load_bytes_loaded": b100, "load_bytes_total": b100, "load_elapsed_ms": 0},
        ):
            load_evts_none: list[dict[str, object]] = []
            sess_none = ht.TuneHorizonSession(model="deepseek-v41-flash", rig_label="Rig", no_tui=True, selected_k=20, total_layers=40)

            def _cb_none(ev: dict[str, object]) -> None:
                if ev.get("event") == "l3_load":
                    load_evts_none.append(ev)
                    sess_none.handle_event(ev)

            run_live_verify_full(
                adapter=adapter, cluster=cluster, fabric=fabric, graph=graph,
                model_slug="deepseek-v41-flash", incumbent_k=20,
                worker_host="127.0.0.1", worker_port=29950, explicit_ks=[18, 20],
                rounds=5, steps=2, step_probe_fn=_probe,
                worker_info=wi_missing,
                on_event=_cb_none,
            )
            self.assertEqual(len(load_evts_none), 1)
            self.assertIsNone(load_evts_none[0]["elapsed_s"])
            frm_none = sess_none.build_current_frame()
            for view in ht.VIEW_MODES:
                plain_none = ht.render_frame(frm_none, view=view, width=96, height=22, color_mode="none")
                self.assertNotIn("GiB/s", plain_none)
                self.assertNotIn("0.1 s", plain_none)
                self.assertNotIn("in 0.0 s", plain_none)
                cv = ht.layout_phase_canvas(frm_none, view=view, width=96, height=22, mono=True)
                audit = ht.audit_canvas(cv, view=view, expected_w=96, expected_h=22)
                self.assertTrue(audit["ok"], f"L3 Load missing elapsed view={view}: {audit['issues']}")
            plain_q = ht.render_frame(frm_none, view="quiet", width=96, height=22, color_mode="none")
            self.assertIn("HF direct load 100% · exact bytes", plain_q)
            self.assertIn("100.0 G loaded", plain_q)

        # 3. Fallback stats-only path (no worker_info, no load_elapsed_ms) also never passes shootout elapsed
        load_evts_fb: list[dict[str, object]] = []
        run_live_verify_full(
            adapter=adapter, cluster=cluster, fabric=fabric, graph=graph,
            model_slug="deepseek-v41-flash", incumbent_k=20,
            worker_host="127.0.0.1", worker_port=29950, explicit_ks=[18, 20],
            rounds=5, steps=2, step_probe_fn=_probe,
            worker_info=None,
            on_event=lambda ev: load_evts_fb.append(ev) if ev.get("event") == "l3_load" else None,
        )
        self.assertEqual(len(load_evts_fb), 1)
        self.assertIsNone(load_evts_fb[0]["elapsed_s"])

    def test_ux2_p2_polish_regressions(self) -> None:
        from tools.tune_runner import _filter_non_progress_stderr

        # 1. Multiple slow-compile phase events for the same kernel must not inflate round_deltas_pct
        sess = ht.TuneHorizonSession(model="mxfp4", rig_label="Mac", stream=_FakeTTY(False))
        sess.handle_event({"event": "phase", "kernel": "moe_gu", "slow": True})
        sess.handle_event({"event": "phase", "kernel": "moe_gu", "slow": True})
        sess.handle_event({"event": "phase", "kernel": "moe_gu", "slow": True})
        self.assertEqual(len(sess.round_deltas_pct), 1)
        self.assertEqual(sess.slow_compile_col, 0)

        # 2. extract_l3_load_ranks must not borrow cross-rank/session elapsed_s when rank load_elapsed_ms is missing
        ranks = ht.extract_l3_load_ranks(
            {"load_bytes_loaded": int(10 * ht.GIB), "load_bytes_total": int(10 * ht.GIB)},
            worker_info={"load_bytes_loaded": int(20 * ht.GIB), "load_bytes_total": int(20 * ht.GIB), "load_elapsed_ms": 4000},
            elapsed_s=99.0,
        )
        by_lbl = {r["label"]: r for r in ranks}
        self.assertIsNone(by_lbl["GPU0"]["elapsed_s"])
        self.assertAlmostEqual(by_lbl["Mac0"]["elapsed_s"], 4.0)

        # 3. open_tune_horizon degrades gracefully on handle_event exception instead of aborting tune,
        #    and ALWAYS restores the hidden terminal cursor on __exit__ (P2-1).
        seen: list[dict[str, object]] = []
        tty = _FakeTTY(True)
        with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False):
            with mock.patch.object(ht.TuneHorizonSession, "handle_event", side_effect=RuntimeError("boom")):
                with ht.open_tune_horizon(
                    on_event=seen.append,
                    model="mxfp4",
                    rig_label="Mac",
                    stream=tty,
                    width=96,
                    height=22,
                    interactive_keys=False,
                ) as cb:
                    self.assertIsNotNone(cb)
                    cb({"event": "phase", "kernel": "k0"})
        self.assertEqual(len(seen), 1)
        self.assertIn("\x1b[?25l", tty.getvalue())
        self.assertIn("\x1b[?25h", tty.getvalue())

        # 4. _filter_non_progress_stderr drops JSONL progress lines while preserving real diagnostics
        mixed_err = (
            '{"event":"phase","kernel":"k0"}\n'
            "FATAL: Metal shader compile failed\n"
            '{"event":"abba_round","round":1}\n'
        )
        self.assertEqual(_filter_non_progress_stderr(mixed_err), "FATAL: Metal shader compile failed")


if __name__ == "__main__":
    unittest.main()
