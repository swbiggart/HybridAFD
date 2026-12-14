# SPDX-License-Identifier: Apache-2.0
"""Offline, synthetic monitor streams. No coordinator, subprocess, weights or clock required."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli import horizon_tui as ht, monitor_cmd as monitor
from cli.main import build_parser, main
from cli.monitor_gate5 import gate5_from_bundle, gate5_from_receipt, matched_draft, shadow_bound
from cli.schemas import BENCHMARK_SCHEMA, EVAL_PROGRESS_SCHEMA


def line(event):
    return json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"


def events():
    rows = []

    def add(event, stage=None, config=None, **kw):
        seq = len(rows)
        rows.append(dict(schema=EVAL_PROGRESS_SCHEMA, seq=seq, event=event, stage=stage, config=config,
                         run_id="r", ts_utc=f"2000-01-01T00:00:{seq:02}Z", **kw))

    family = dict(id="screen", m=1, scope="non-base")
    second = dict(id="final", m=2, scope="planned")
    suites = [dict(id="math", n=10)]
    cfg = dict(quant_cuda="fp8", quant_mac="q", local_layers=1, local_mask=None, role="candidate", twin_of=None)
    add("run_start", model="M", synthetic=True, publishable=False, hardware=dict(
        gpu="G", mac="M", vram_gib=None, mac_ram_gib=None, link=None), floor="f", base="ref",
        roster=["ref", "f", "x"], suites=suites, holm_family=family, stage2_holm_family=second,
        emitter="offline", corpus_sha256="a"*64)
    add("config_start", 1, "x", positions_total=10, **cfg)
    progress = dict(positions_total=10, prompts_total=2, top1_agree_pct=90, kl_lb_mean=.021,
                    kl_lb_prompt_eq=.023, kl_imputed_mean=9, max_kl=None, n_eff=1,
                    exercised=dict(int8_prefill=False, max_chunk_rows=2))
    for n in (1, 2):
        add("s1_progress", 1, "x", positions_done=n*5, prompts_done=n, prompt="π"+str(n),
            alignment=dict(aligned=n*5, dropped=0, misaligned=0, length_mismatch=0, nll_aligned=n*5),
            floor_verdict="no_ci" if n == 1 else "inside_floor", interim=True,
            floor=None if n == 1 else dict(kl_lb_mean=.02, kl_lb_ci95=[.01, .03]),
            kl_lb_ci95=None if n == 1 else [.012, .031], **progress)
    add("flag", 1, "x", kind="outlier", severity="warn", at=2, text="π · uneven weights")
    add("hw", 1, "x", swap_used_mb=None, swap_status="NOT_VERIFIED", vram_used_gib=None, vram_total_gib=None,
        mac_wired_gib=None, mac_wired_cap_gib=None, tok_s=None, drafter_mode=None)
    rows.append(dict(rows[3], event="s1_config_done", seq=len(rows), interim=False, prompt=None,
                     ts_utc="2000-01-01T00:00:06Z", capture_sha256="b"*64, capture_path="cap.json"))
    add("pairwise", 1, family=family, pairs=[dict(a="f", b="x", a_wins=1, b_wins=0, ties=1, p_raw=1, p_holm=1,
                                                 verdict="no_call", delta_prompt_eq=.003)])
    add("config_start", 2, "x", suites=suites, **cfg)
    add("s2_progress", 2, "x", suite="math", total=10, done=3, done_source="request_counter", scored=False)
    add("s2_suite_done", 2, "x", suite="math", n=10, passes=7, score=.7, wilson95=[.4,.89],
        vs_base=dict(base_only=2, cand_only=1, mcnemar_p_raw=1), delta_pp=-10, delta_ci95_pp=[-59.778192603074324, 47.31745046592247],
        mde_pp=dict(psi_10=None, psi_15=None, alpha=.05, power=.8, comparisons=1), samples_path="result.jsonl")
    add("pairwise", 2, family=dict(second, eliminated_hypotheses=1), pairs=[dict(
        a="ref", b="x", suite="math", a_wins=2, b_wins=1, ties=7, p_raw=1, p_holm=1, verdict="no_call", delta_pp=-10)])
    add("run_done", status="ok", reason=None, report_paths=["report.json"])
    return rows


def bundle():
    schedule = "staggered_2mb_cabi"
    point = dict(B_window_rows=3, measured_step_ms=10,
                 dual=dict(t_dual_ms=7, t_cp_lb_ms=7, t_cuda_cap_lb_ms=4, t_wire_cap_lb_ms=2,
                           t_wire_tx_cap_lb_ms=2, t_wire_rx_cap_lb_ms=1, t_mac_cap_lb_ms=3,
                           constraint_slacks_ms=dict(additive=False)),
                 soundness=dict(measurement_present=True, dual_sound=True, dual_inversion=False,
                                component_floors_sound=True, t_dual_le_t_primal=True),
                 primal=dict(schedule=schedule, replay_trivial_identity=False, replay_gate_trusted=True,
                             step_ms=10.2, step_replay_err_pct=2, upper_replay_err_pct=4),
                 gap_attribution=dict(resource_slacks_ms=dict(additive=False), total_gap_ms=3, schedule_gap_ms=3.2,
                                      replay_residual_ms=-.2, additive_2term=True, decomposition_status="verified_2term"))
    ids = dict(synthetic=True, publishable=False, model_id="M", receipt_id="test")
    return dict(**ids, phase="c2", window_rows=3, timers=dict(step_ms=10, local_ms=5, rpc_ms=9, gpu_ms=6,
                overlap_saved_ms=2), sidecar=dict(**ids, schema="hybridafd.gate5_dag_bound.v1", status="ok",
                schedule_family=schedule, telemetry_version=2, soundness=dict(points_evaluated=1, all_points_sound=True,
                all_component_floors_sound=True), criterion1_stage_identity=dict(applicable=True, within_1pct=True,
                status="pass", rel_err_pct=.4), concurrency_points=dict(c2=point)))


def paired():
    def stream(i):
        return dict(request_sha256=f"{i:064x}", sha256="a"*64, framed_sha256="b"*64, verified_stream=True,
                    stream_precision="exact", prompt_tokens=4, completion_tokens=11, finish_reason="length")
    run = dict(run_config=dict(commit="a"*40, parallel_slots=2, context_len=200, thinking_mode="off",
                               drafter_selection="primary", drafts_disabled=False),
               evidence=dict(raw_sha256="1"*64), c1=dict(pooled_tok_s=50, prompts=dict(a=dict(stream(1), decode_s=.2))),
               concurrency=[dict(concurrency=2, succeeded=2, agg_tok_s=22, wall_s=1, agg_method="wall",
                                 total_out_tokens=22, total_decode_tokens=20, min_completion_tokens=11,
                                 max_completion_tokens=11, stream_evidence=[stream(2),stream(3)])])
    ref = deepcopy(run)
    ref["run_config"].update(drafter_selection="none", drafts_disabled=True)
    ref["evidence"]["raw_sha256"] = "2"*64
    ref["c1"]["pooled_tok_s"] = 25
    ref["c1"]["prompts"]["a"]["decode_s"] = .4
    ref["concurrency"][0].update(agg_tok_s=44, wall_s=.5)
    ref["concurrency"][0]["stream_evidence"].reverse()
    return dict(run, undrafted_control="reference", controls=dict(reference=ref))


class TestStream(unittest.TestCase):
    def setUp(self):
        self.rows = events()
        self.lines = list(map(line, self.rows))
        self.tail = monitor.EvalTail("-")

    def test_cumulative_progress_and_family_close(self):
        tail = self.tail
        for i, raw in enumerate(self.lines):
            self.assertEqual(len(tail.feed(raw, i)), 1)
            st = tail.state
            if i == 2:
                self.assertEqual(st.eta(), 1)
                self.assertIn("interim", ht.render_frame(st))
            if i == 6:
                self.assertEqual(st.current["positions_done"], 10)
                self.assertEqual(len(st.traces[st.key]), 2)
                self.assertIn("LB 0.0210", ht.render_frame(st))
                self.assertIn("swap ? unverified", ht.render_frame(st))
            if i == 9:
                text = ht.render_frame(st)
                self.assertIn("3 requests", text)
                self.assertNotIn("70.0%", text)
                self.assertNotIn("0.0%", text)
                self.assertFalse(st.hw)
            if i == 10:
                self.assertFalse(st.closed(2))
                self.assertIn("raw, Holm pending", ht.render_frame(st))
        self.assertTrue(st.closed(2))
        text = ht.render_frame(st)
        for term in ("Holm(m=2)", "no call", "7 ties", "10 matched", "−10.00 pp", "Wilson 95%", "execution status only"):
            self.assertIn(term, text)
        self.assertEqual(st.summary()["families"][1]["eliminated_hypotheses"], 1)
        tail.session.select("s")
        self.assertTrue(st.closed(1))
        self.assertIn("Holm(m=1)", ht.render_frame(st))
        tail.session.select("c")
        self.assertEqual(st.config, "ref")
        tail.session.select("f")
        self.assertEqual(st.key, (2, "x", "math"))

    def test_utf8_split_gap_and_staleness(self):
        t = self.tail
        raw = b"".join(self.lines[:3])
        end = raw.index("π".encode()) + 1
        self.assertEqual(len(t.feed(raw[:end], 0)), 2)
        self.assertTrue(t.state.partial)
        t.feed(raw[end:], 1)
        self.assertEqual(t.state.current["prompt"], "π1")
        t.feed(line(dict(self.rows[3], event="future", seq=4)), 2)
        t.feed(self.lines[2], 2.6)
        self.assertEqual((t.state.gaps, t.state.unknown, t.state.bad), (1, 1, 1))
        self.assertTrue(t.stale(2.6))
        self.assertIn("stale", ht.render_frame(t.state))
        self.assertEqual(t.state.current["prompts_done"], 1)

    def test_invalid_framing_and_history(self):
        t = self.tail
        for bad in (b"\xff\n", b"{}\n", b'{"a":1,"a":2}\n', b"!"*40000+b"\n",
                    line(dict(self.rows[0], model="\033[2J")), line(dict(self.rows[0], seq=True))):
            self.assertEqual(t.feed(bad), [])
        self.assertEqual(t.state.bad, 6)
        t.feed(b"".join(self.lines[:3]))
        for patch_ in (dict(run_id="other"), dict(config="absent"), dict(prompts_done=0, kl_lb_ci95=None),
                       dict(positions_total=999), dict(kl_lb_mean=float("nan")), dict(seq=1)):
            self.assertEqual(t.feed(line(dict(self.rows[3], **patch_))), [])
        t.feed(b"".join(self.lines[3:9]))
        self.assertFalse(t.feed(line(dict(self.rows[9], passes=3))))
        t.feed(b"".join(self.lines[9:11]))
        for bad in (dict(self.rows[11], family=dict(id="new",m=1)),
                    dict(self.rows[11], pairs=[dict(self.rows[11]["pairs"][0], ties=2)])):
            self.assertFalse(t.feed(line(bad)))
        self.assertFalse(t.state.closed(2))
        t.feed(b"".join(self.lines[11:]))
        self.assertFalse(t.feed(line(dict(self.rows[-1], seq=20))))
        self.assertEqual(t.state.final["status"], "ok")

    def test_tail_append_rotate_truncate(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "progress"
            p.write_bytes(self.lines[0] + self.lines[1][:-1])
            t = monitor.EvalTail(p)
            self.assertEqual(len(t.poll()), 1)
            self.assertFalse(t.poll())
            with p.open("ab") as output:
                output.write(b"\n" + self.lines[2])
            self.assertEqual(len(t.poll()), 2)
            p.write_bytes(b"")
            t.poll()
            self.assertFalse(t.state.run)
            p.write_bytes(b"".join(self.lines))
            t.poll()
            self.assertTrue(t.state.final)
            replacement = Path(td) / "new"
            replacement.write_bytes(line(dict(self.rows[0], run_id="new")))
            p.unlink()
            self.assertFalse(t.poll())
            self.assertTrue(t.state.final)
            replacement.replace(p)
            t.poll()
            self.assertEqual(t.state.resets, 2)
            self.assertEqual(t.state.run["run_id"], "new")
            self.assertFalse(t.state.final)
            self.assertFalse(t.state.snapshots)
            p.write_bytes(line(dict(self.rows[0], run_id="third")) + self.lines[1])
            t.poll()
            self.assertEqual((t.state.resets, t.state.run["run_id"], t.state.bad), (3, "third", 1))

    def test_unexercised_twin_and_unclosed_chunks(self):
        rows = self.rows
        rows[0]["holm_family"]["m"] = 2
        rows[1]["twin_of"] = "f"
        self.tail.feed(b"".join(map(line, rows[:8])))
        st = self.tail.state
        self.assertFalse(st.closed(1))
        self.assertEqual(st.summary()["families"][0]["pairs"], [])
        self.assertFalse(self.tail.feed(line(dict(rows[7], seq=8))))
        text = ht.render_frame(st)
        self.assertIn("? unmeasured", text)
        self.assertIn("Holm pending (m=2)", text)
        self.assertNotIn("1 tie", text)
        self.assertNotIn("inside floor", text)
        rows[8]["twin_of"] = "f"
        self.tail.feed(b"".join(map(line, rows[8:])))
        text = ht.render_frame(st)
        self.assertIn("? unmeasured", text)
        self.assertNotIn("7 ties", text)
        self.assertNotIn("−10.0", text)

    def test_matched_interval_guard_and_exact_byte_boundary(self):
        t = self.tail
        first = line(dict(self.rows[0], extra=""))
        exact = line(dict(self.rows[0], extra="x" * (8192 - len(first))))
        self.assertEqual(len(exact), 8192)
        self.assertFalse(t.feed(exact[:-1] + b" \n"))
        t.feed(exact + b"".join(self.lines[1:5]))
        t.feed(line(dict(self.rows[5], swap_used_mb=5, swap_status="FAIL")))
        t.feed(self.lines[6])
        pair = self.rows[7]["pairs"][0]
        pair["delta_prompt_eq_ci95"] = [.02, .01]
        self.assertFalse(t.feed(line(self.rows[7])))
        pair["delta_prompt_eq_ci95"] = [.001, .005]
        self.assertTrue(t.feed(line(self.rows[7])))
        text = ht.render_frame(t.state)
        self.assertIn("[.0010,.0050]", text)
        self.assertIn("swap 5M FAIL", text)
        self.assertEqual(t.state.bad, 2)

    def test_single_stage_repeat_and_scored_progress(self):
        start = self.rows[0]
        start["holm_family"] = start.pop("stage2_holm_family")
        t = self.tail
        t.feed(line(start) + line(dict(self.rows[8], seq=1)))
        scored = dict(self.rows[9], done_source="samples", seq=2, scored=True, passes=2,
                      wilson95=[.2, .9], vs_base=dict(base_only=1, cand_only=0, mcnemar_p_raw=1))
        self.assertTrue(t.feed(line(scored)))
        self.assertIn("66.7%", ht.render_frame(t.state))
        self.assertEqual(t.state.repeat(), "f")
        self.assertFalse(t.feed(line(dict(self.rows[9], seq=3))))
        self.assertFalse(t.feed(line(dict(self.rows[10], seq=3, n_paired=9))))
        self.assertFalse(t.feed(line(dict(self.rows[10], seq=3, delta_pp=10))))
        self.assertTrue(t.feed(line(dict(self.rows[10], seq=3))))
        self.assertFalse(t.feed(line(dict(self.rows[11], seq=4, pairs=[dict(self.rows[11]["pairs"][0], b="f")]))))
        self.assertTrue(t.feed(line(dict(self.rows[11], seq=4))))
        self.assertTrue(t.state.closed(2))

    def test_impossible_probabilities_cannot_close_a_family(self):
        t = self.tail
        t.feed(b"".join(self.lines[:10]))
        final = self.rows[10]
        forged = dict(final, vs_base=dict(final["vs_base"], mcnemar_p_raw=.015))
        self.assertFalse(t.feed(line(forged)))
        self.assertFalse(t.feed(line(dict(final, delta_ci95_pp=[-10.1, -9.9]))))
        self.assertTrue(t.feed(line(final)))
        self.assertFalse(t.feed(line(dict(self.rows[11], pairs=[
            dict(self.rows[11]["pairs"][0], p_raw=.015, p_holm=.03, verdict="clears_holm")]))))
        self.assertFalse(t.state.closed(2))
        self.assertTrue(t.feed(self.lines[11]))
        self.assertTrue(t.state.closed(2))

    def test_family_adjustment_rechecked_before_publish(self):
        t = self.tail
        t.feed(b"".join(self.lines[:7]))
        pair = dict(self.rows[7]["pairs"][0], a_wins=2, ties=0, p_raw=.5, p_holm=1)
        self.assertFalse(t.feed(line(dict(self.rows[7], pairs=[pair]))))
        self.assertFalse(t.state.closed(1))
        pair["p_holm"] = .5
        self.assertTrue(t.feed(line(dict(self.rows[7], pairs=[pair]))))
        self.assertTrue(t.state.closed(1))

    def test_interactive_pipe_cannot_be_commands(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        source = io.BytesIO(b"q\n\x1b[H\n" + b"".join(self.lines))
        args = build_parser().parse_args(["monitor", "--eval", "-", "--color", "truecolor"])
        with patch.object(sys, "stdin", source), patch.object(sys, "stdout", Terminal()), patch.dict(
                os.environ, TERM="xterm", NO_COLOR="1"), patch.object(monitor, "_TerminalSession") as session, patch.object(
                monitor, "resolve_monitor_endpoints", side_effect=AssertionError):
            term = session.return_value.__enter__.return_value
            term.stop_requested = False
            term.read_key.side_effect = AssertionError
            result = monitor.run_monitor_cmd(args)
            frames = [c.args[0] for c in term.paint.call_args_list]
        session.assert_called_once_with(keys=False)
        self.assertEqual((result["bad"], result["eof"], result["run_done"]["status"]), (2, True, "ok"))
        self.assertTrue(frames and all("\x1b" not in s for s in frames))
        self.assertIn("EOF", frames[-1])

    def test_stdin_and_redirect_never_connect(self):
        def invoke(*args):
            output = io.StringIO()
            stream = io.TextIOWrapper(io.BytesIO(b"".join(self.lines[:-1]) + self.lines[-1][:-1]))
            with patch.object(sys, "stdin", stream), redirect_stdout(output), patch.object(
                    monitor, "resolve_monitor_endpoints", side_effect=AssertionError), patch.object(
                    monitor, "_TerminalSession", side_effect=AssertionError):
                self.assertEqual(main(["monitor", "--eval", "-", "--worker", "bad", *args]), 0)
            self.assertNotIn("\x1b", output.getvalue())
            return output.getvalue()
        with patch.object(monitor, "_HORIZON_TUI_AVAILABLE", False):
            obj = json.loads(invoke("--json"))
        self.assertIsNone(obj["run_done"])
        self.assertEqual((obj["bad"], obj["eof"]), (1, True))
        self.assertIn("EOF", invoke("--once"))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "out.svg"
            invoke("--render-svg", str(path))
            ET.parse(path)
            for args, code in [(["--eval", td], 21), (["--eval", ""], 2), (["--eval", "-", "--replay", "x"], 2)]:
                with redirect_stdout(io.StringIO()), patch.object(monitor, "resolve_monitor_endpoints", side_effect=AssertionError):
                    self.assertEqual(main(["monitor", *args, "--json"]), code)


class TestGate5(unittest.TestCase):
    def test_activity_without_stage_timers_and_duplicate_meters(self):
        def metrics(n, extra=""):
            return monitor.parse_prometheus_metrics(
                f"tensorfold:prompt_tokens_total {n*100}\ntensorfold:prompt_tokens_cached_total {n*50}\n"
                f"tensorfold:prefix_cache_hits_total {n*50}\ntensorfold:mtp_drafted_total {n*8}\n"
                f"tensorfold:mtp_accepted_total {n*6}\n" + extra)

        def ingest(bad=""):
            engine = monitor.MonitorEngine(local_swap_mode="off", swap_probe_fn=lambda: None)
            for n in (1, 2):
                stats = dict(model="M", calls=n, rows=n*4, active_drafter="mtp1", telemetry_version=2,
                             schedule_family="two_lane_intra_layer")
                frame = engine.ingest(now_mono=n*.5, stats=stats, stats_ok=True, health=dict(active_slots=2),
                                      api_ok=True, metrics=metrics(n, bad if n == 2 else ""), workers={})
            return frame.gate5_data()

        out = ingest()
        self.assertEqual(out.cache, dict(cached=50, total=100, unit="tokens"))
        self.assertEqual(out.draft["acceptance_pct"], 75)
        self.assertFalse(out.timers)
        self.assertIsNone(out.primary)
        self.assertNotIn("speedup_x", out.draft)
        self.assertFalse(ingest("tensorfold:prompt_tokens_total 200\n").cache)
        self.assertNotIn("accepted", ingest("tensorfold:mtp_drafted_total 16\n").draft)

    def test_model_free_independent_and_missing_fields(self):
        for invalid in (None, 0, -1, True, float("nan"), float("inf")):
            info = monitor.occupancy_from_stats(dict(step_ms=invalid, local_ms=2, rpc_ms=10, gpu_ms=4))
            self.assertTrue(all(value is None for value in info.values()))
        info = monitor.occupancy_from_stats(dict(step_ms=3, local_ms=1, rpc_ms=4))
        self.assertEqual(info, dict(cuda_busy_pct=33.33, mac_busy_pct=None, wire_share_pct=None, serial_bubble_ms=2))
        info = monitor.occupancy_from_stats(dict(step_ms=3, rpc_ms=1, gpu_ms=2))
        self.assertEqual(info, dict(cuda_busy_pct=None, mac_busy_pct=66.67, wire_share_pct=0, serial_bubble_ms=None))

    def test_raw_counters_same_window_and_no_held_overlap(self):
        def sample(n):
            return dict(model="M", active_drafter="dflash2", stats_schema=2, telemetry_version=2,
                        schedule_family="staggered_2mb_cabi", window_calls=n, window_rows=n*3, prefill_calls=1,
                        us_l0_to_k=n*2000, us_rtx_upper_only=n*2000, us_upper_total=n*7000, us_lm_head=n*1000,
                        us_dspark=0, us_wire_rtt=n*9000, us_mac_gpu=n*6000, us_mac_wall=n*7000,
                        us_overlap_saved=n*2000, prompt_tokens_total=n*32, cached_tokens_total=n*8,
                        draft_tokens_proposed=n*4, draft_tokens_accepted=n*2)

        def ingest(engine, n, now, lifetime=False, **changes):
            workers = {f"r{i}":dict(moe_calls=n, total_gpu_us=n*(100+i*10)) for i in range(2)}
            stats = dict(sample(n), **changes)
            if lifetime:
                del stats["draft_tokens_accepted"], stats["draft_tokens_proposed"]
                stats.update(dspark_calls=n, drafter_accept_rate=.75)
            return engine.ingest(now_mono=now, stats=stats, stats_ok=True, api_ok=True,
                                 health=dict(active_slots=2), metrics=None, workers=workers)

        def start():
            engine = monitor.MonitorEngine(local_swap_mode="off", swap_probe_fn=lambda: None)
            self.assertFalse(ingest(engine, 10, 0).gate5_data().timers)
            return engine

        engine = start()
        frame = ingest(engine, 15, .5)
        self.assertNotIn("gate5", frame.to_dict())
        data = frame.gate5_data()
        self.assertEqual(data.timers, dict(step_ms=10, local_ms=5, exposed_ms=5, rpc_ms=9,
                                           gpu_ms=6, overlap_saved_ms=2))
        self.assertEqual(data.occupancy, dict(cuda_busy_pct=50, mac_busy_pct=60, wire_share_pct=30,
                                             serial_bubble_ms=4))
        self.assertEqual(data.draft["acceptance_pct"], 50)
        self.assertNotIn("speedup_x", data.draft)
        self.assertEqual(data.cache["cached"], 40)
        self.assertAlmostEqual(data.imbalance["spread_pct"], 10)
        self.assertEqual(ingest(engine, 18, 1).gate5_data().step_range_ms, (10, 10))
        self.assertFalse(ingest(engine, 18, 1.5).gate5_data().timers)
        for n, at, delta in [(15, 2, {}), (15, .5, dict(model="other")), (15, .5, dict(model=None)),
                             (15, .5, dict(us_lm_head=None)), (15, .5, dict(us_wire_rtt=0)),
                             (15, .5, dict(us_dspark=float("nan"))), (15, .5, dict(prefill_calls=2)),
                             (15, .5, dict(us_upper_total=70001)), (15, .5, dict(window_calls=True)),
                             (5, .5, {}), (10, .5, {})]:
            with self.subTest(n=n, at=at, delta=delta):
                data = ingest(start(), n, at, **delta).gate5_data()
                self.assertFalse(data.timers)
                self.assertTrue(data.issue)
                self.assertIsNone(data.primary)
        self.assertIsNone(ingest(start(), 15, .5, us_overlap_saved=1).gate5_data().timers["overlap_saved_ms"])
        engine = start()
        ingest(engine, 15, .5, us_overlap_saved=1)
        self.assertIsNone(ingest(engine, 20, 1).gate5_data().timers["overlap_saved_ms"])
        self.assertFalse(ingest(start(), 15, .5, window_rows=30).gate5_data().timers)
        self.assertFalse(ingest(start(), 15, .5, model_id="other").gate5_data().timers)
        engine = monitor.MonitorEngine(local_swap_mode="off", swap_probe_fn=lambda: None)
        ingest(engine, 10, 0, lifetime=True)
        data = ingest(engine, 15, .5, lifetime=True).gate5_data()
        self.assertIn("75.0% accepted · lifetime", ht.render_frame(data))
        self.assertNotIn("acceptance_pct", data.draft)

    def test_shadow_faults_and_signed_residual(self):
        raw = bundle()
        d = gate5_from_bundle(raw)
        self.assertFalse(d.is_certification)
        self.assertEqual(d.bound["replay_residual_ms"], -.2)
        self.assertEqual(d.occupancy["serial_bubble_ms"], 4)
        self.assertEqual(d.timers["overlap_saved_ms"], 2)
        for name, kind, mutation in (
            ("model", "occupancy_only", lambda r,p:r.update(model_id="wrong")),
            ("phase", "occupancy_only", lambda r,p:r.update(phase="c1")),
            ("v1", "occupancy_only", lambda r,p:r["sidecar"].update(telemetry_version=1)),
            ("window", "occupancy_only", lambda r,p:r.update(window_rows=2)),
            ("stage", "occupancy_only", lambda r,p:r["sidecar"]["criterion1_stage_identity"].update(rel_err_pct=1.1)),
            ("missing", "occupancy_only", lambda r,p:p.pop("measured_step_ms")),
            ("floor", "occupancy_only", lambda r,p:p["soundness"].update(component_floors_sound=False)),
            ("dual", "occupancy_only", lambda r,p:p["dual"].update(t_dual_ms=12)),
            ("schedule", "occupancy_only", lambda r,p:p["primal"].update(schedule="serial")),
            ("trivial", "no_attribution", lambda r,p:p["primal"].update(replay_trivial_identity=True)),
            ("trust", "no_attribution", lambda r,p:p["primal"].update(replay_gate_trusted=False)),
            ("gate", "no_attribution", lambda r,p:p["primal"].update(upper_replay_err_pct=5.01)),
            ("slacks", "no_attribution", lambda r,p:p["gap_attribution"]["resource_slacks_ms"].update(additive=True)),
            ("corrupt", "no_attribution", lambda r,p:p["gap_attribution"].update(replay_residual_ms=.2)),
        ):
            with self.subTest(name=name):
                copy = deepcopy(raw)
                mutation(copy, copy["sidecar"]["concurrency_points"]["c2"])
                result = shadow_bound(copy)
                self.assertEqual(result["status"], kind)
                self.assertNotIn("schedule_gap_ms", result)

    def test_shadow_requires_explained_component_floors(self):
        for field, v in (("t_cp_lb_ms", 0), ("t_wire_tx_cap_lb_ms", None), ("t_cp_lb_ms", 6),
                         ("jensen_mix_gap_ms", .1), ("max_expected_component_ms", 5)):
            data = bundle()
            data["sidecar"]["concurrency_points"]["c2"]["dual"][field] = v
            self.assertEqual(shadow_bound(data)["status"], "occupancy_only")
        data = bundle()
        data["sidecar"]["concurrency_points"]["c2"]["dual"].update(
            t_cp_lb_ms=6, jensen_mix_gap_ms=1, max_expected_component_ms=6)
        self.assertEqual(shadow_bound(data)["status"], "shadow_only")

    def test_full_receipt_and_compact_summary(self):
        data = bundle()
        dag = data["sidecar"]
        point = dag["concurrency_points"]["c2"]
        doc = dict(schema=BENCHMARK_SCHEMA, id="test", rig=dict(id="rig"), engine=dict(commit="a"*40),
                   topology=dict(model=dict(id="M")), fingerprint_schema=2, synthetic=True, publishable=False,
                   metrics=dict(paired(), roofline=dict(dag_bound=dag),
                                concurrency_stats=dict(c2=dict(model="M", step_ms=10, window_calls=5, window_rows=15,
                                                               schedule_family=dag["schedule_family"], telemetry_version=2))))
        self.assertEqual(gate5_from_receipt(doc, "c2").bound["status"], "shadow_only")
        dag.update(informational=True, criterion1_status="pass", criterion1_discrepancy_pct=.4)
        for k in ("model_id", "receipt_id", "criterion1_stage_identity"):
            dag.pop(k)
        dag["concurrency_points"]["c2"] = dict(B_window_rows=3, measured_step_ms=10, t_primal_ms=10.2,
                                                t_dual_ms=7, dual_inversion=False, dual_sound=True,
                                                component_floors_sound=True, counterfactuals=point.get("counterfactuals"))
        self.assertEqual(shadow_bound(data)["status"], "occupancy_only")
        self.assertEqual(gate5_from_receipt(doc, "c2").bound["status"], "no_attribution")
        dag.pop("criterion1_discrepancy_pct")
        self.assertEqual(gate5_from_receipt(doc, "c2").bound["status"], "occupancy_only")

    def test_replay_requires_full_matching_configuration_and_explicit_precision(self):
        doc = dict(schema=BENCHMARK_SCHEMA, fingerprint_schema=2, topology=dict(model=dict(id="M")),
                   engine=dict(commit="a"*40, precision="exact"), metrics=paired())
        self.assertEqual(gate5_from_receipt(doc, "c1").draft["speedup_x"], 2)
        for key in ("gpus", "kv_pool_tokens", "rank1_local_layers", "new_setting"):
            other = deepcopy(doc)
            other["metrics"]["controls"]["reference"]["run_config"][key] = 1
            self.assertFalse(gate5_from_receipt(other, "c1").draft)
        other = deepcopy(doc)
        other["metrics"]["undrafted_control"] = "resident"
        other["metrics"]["controls"]["resident"] = other["metrics"]["controls"].pop("reference")
        self.assertFalse(gate5_from_receipt(other, "c1").draft)
        del doc["engine"]["precision"]
        self.assertFalse(gate5_from_receipt(doc, "c1").draft)

    def test_receipt_provenance_and_standalone_identity(self):
        from cli.schemas import STANDALONE_BASELINE_SCHEMA
        doc = dict(schema=STANDALONE_BASELINE_SCHEMA, fingerprint_schema=2, model=dict(slug="M"),
                   engine=dict(commit="a"*40, precision="exact"), metrics=paired())
        for field in ("rig", "topology"):
            for marker in ({"simulated": {"cap_gib": 78}}, {"nodes": [{"simulated": {"cap_gib": 78}}]}):
                replay = gate5_from_receipt(dict(doc, **{field: marker}), "c1")
                self.assertEqual(replay.origin, "SIM")
                self.assertEqual(replay.draft["speedup_x"], 2)

    def test_only_compare_controls_with_matching_native_evidence(self):
        doc = dict(schema=BENCHMARK_SCHEMA, fingerprint_schema=2, topology=dict(model=dict(id="M")),
                   engine=dict(commit="a"*40, precision="exact"), metrics=paired())
        for name in ("resident2", "resident_ref", "Resident", "optional-resident"):
            m = deepcopy(doc["metrics"])
            m["undrafted_control"] = name
            m["controls"][name] = m["controls"].pop("reference")
            self.assertFalse(gate5_from_receipt(dict(doc, metrics=m), "c1").draft)
        for meta in (dict(plan_identity=dict(gpus=2)), dict(synthetic=True), dict(source="projected"),
                     dict(publishable=False), dict(simulated=True), dict(memory=dict(swap_mb=512)),
                     dict(afd_stats=dict(swap_used_mb=1)), dict(afd_stats=dict(worker_info=dict(swap_used_mb=3))),
                     dict(memory=dict(nodes=[dict(kind="cuda"), dict(kind="cuda")]))):
            other = deepcopy(doc)
            other["metrics"]["controls"]["reference"].update(meta)
            self.assertFalse(gate5_from_receipt(other, "c1").draft, meta)
        for key in ("rank1_local_layers", "gpus", "tp", "kv_pool_tokens", "kv_pages_total",
                    "remote_layers", "local_mask", "engram_offload"):
            for field in ("afd_stats", "concurrency_stats", "plan_identity"):
                other = deepcopy(doc)
                runs = other["metrics"]
                for run, v in ((runs, 1), (runs["controls"]["reference"], 2)):
                    marker = {key: str(v) if key == "local_mask" else v}
                    run[field] = dict(c2=marker) if field == "concurrency_stats" else marker
                self.assertFalse(gate5_from_receipt(other, "c2").draft, (field, key))
        for meta in (dict(afd_stats=dict(mac_simulate_256gb=True)),
                     dict(concurrency_stats=dict(c1=dict(mac_simulate_256gb=True))),
                     dict(roofline=dict(dag_bound=dict(simulated=True)))):
            other = dict(doc, metrics=dict(doc["metrics"], **meta))
            for phase in ("c1", "c2"):
                self.assertEqual(gate5_from_receipt(other, phase).origin, "SIM")

    def test_coordinator_metadata_survives_location_and_encoding_changes(self):
        # These are emitted by the native C-ABI and Zig formatters. Keep a real
        # positive control with unequal counters beside each mutation.
        def attach(run, where, record):
            if where == "concurrency_stats":
                run[where] = {"c2": record}
            elif where.startswith("breakdown."):
                run.setdefault("breakdown", {})[where.split(".")[1]] = record
            elif where.startswith("telemetry."):
                run.setdefault("telemetry", {})[where.split(".")[1]] = record
            else:
                run[where] = record

        common = dict(max_slots=2, mac_start_layer=21, mac_simulate_256gb=0, engram_bytes=0, pingpong=1,
                      intra_pingpong=1, cuda_graph_enabled=False, cuda_tuning_loaded=True,
                      fp8_wire_enabled=False, transport="tcp", model_type="m", schedule_family="two_lane_intra_layer",
                      worker_info=dict(low_power_mode=False, wired_limit_mb=0, tuning_sha256="c"*64),
                      placement=dict(local_layers=21), mac_health=dict(num_remote_layers=17),
                      cuda_segment_graphs=dict(enabled=True, hits=100), kv_pages_total=50, new_setting=22)
        changes = dict(max_slots=16, mac_start_layer=22, mac_simulate_256gb=1, engram_bytes=202758040592,
                       pingpong=0, intra_pingpong=0, cuda_graph_enabled=True, cuda_tuning_loaded=False,
                       fp8_wire_enabled=True, transport="rdma", model_type="x", schedule_family="standalone",
                       placement=dict(local_layers=11), mac_health=dict(num_remote_layers=16), kv_pages_total=51,
                       cuda_segment_graphs=dict(enabled=False, hits=20), new_setting=23)
        for where in ("afd_stats", "concurrency_stats", "breakdown.afd_stats", "breakdown.afd_stats_c1",
                      "telemetry.afd_stats"):
            doc = dict(schema=BENCHMARK_SCHEMA, fingerprint_schema=2, topology=dict(model=dict(id="M")),
                       engine=dict(commit="a"*40, precision="exact"), metrics=paired())
            runs = doc["metrics"]
            left = dict(common, rpc_calls=55, avg_mac_gpu_us=90, drafter_mode="dflash2")
            right = dict(common, rpc_calls=99, avg_mac_gpu_us=100, drafter_mode="none",
                         cuda_segment_graphs=dict(enabled=True, hits=30))
            attach(runs, where, left)
            reference = runs["controls"]["reference"]
            attach(reference, where, right)
            self.assertEqual(gate5_from_receipt(doc, "c2").draft["speedup_x"], .5)
            for field, value in changes.items():
                attach(reference, where, dict(right, **{field: value}))
                self.assertNotIn("speedup_x", gate5_from_receipt(doc, "c2").draft, (where, field))
            for field, value in (("low_power_mode", True), ("wired_limit_mb", 200000), ("tuning_sha256", "d"*64)):
                bad = dict(right, worker_info=dict(right["worker_info"], **{field: value}))
                attach(reference, where, bad)
                self.assertNotIn("speedup_x", gate5_from_receipt(doc, "c2").draft, (where, field))

    def test_nested_guards_and_simulated_caps_must_agree(self):
        for path, key, value in (
            (("telemetry",), "simulated", True), (("hardware",), "gpus", 2),
            (("telemetry",), "swap_used_mb", 512),
            (("afd_stats", "worker_info", "mac_health"), "swap_used_mb", 9),
            (("c1",), "swap_delta_mb", 77), (("concurrency", 0), "swap_delta_mb", 77),
            ((), "control_kind", "resident"), ((), "resident", True),
            *((("memory",), k, 5) for k in ("swap_used_gb", "swap_used", "swapouts", "swap_pages", "swap_kb")),
        ):
            doc = dict(schema=BENCHMARK_SCHEMA, fingerprint_schema=2, topology=dict(model=dict(id="M")),
                       engine=dict(commit="a"*40, precision="exact"), metrics=paired())
            target = doc["metrics"]["controls"]["reference"]
            for k in path:
                target = target[k] if isinstance(k, int) else target.setdefault(k, {})
            target[key] = value
            self.assertFalse(gate5_from_receipt(doc, "c1").draft, (path, key))
        for a, b in ((dict(simulate_32gb=True), dict(mac_simulate_96gb=True)),
                     (dict(rig=dict(simulated=dict(cap_gib=31.8))), dict(rig=dict(simulated=dict(cap_gib=95)))),
                     (dict(worker_info=dict(low_power_mode=True)), dict(worker_info=dict(low_power_mode=True))),
                     (dict(worker_info=dict(wired_limit_mb=8)), dict(worker_info=dict(wired_limit_mb=8)))):
            doc["metrics"] = dict(paired(), **a)
            doc["metrics"]["controls"]["reference"].update(b)
            self.assertFalse(gate5_from_receipt(doc, "c1").draft, (a, b))

    def test_control_evidence_independent_of_occupancy(self):
        m = paired()
        doc = dict(schema=BENCHMARK_SCHEMA, fingerprint_schema=2, topology=dict(model=dict(id="M")),
                   synthetic=True, publishable=False, engine=dict(commit="a"*40, precision="exact"), metrics=m)
        m["concurrency_stats"] = dict(c2=dict(is_decode_delta=False, prefill_calls=2))
        one = gate5_from_receipt(doc, "c1")
        many = gate5_from_receipt(doc, "c2")
        self.assertIn("2.00× net · C=1 pooled", ht.render_frame(one))
        self.assertIn("0.50× net · C=2 wall", ht.render_frame(many))
        self.assertFalse(many.timers)
        self.assertIn("mixed prefill", many.issue)
        self.assertFalse(gate5_from_receipt(doc, "c8").draft)
        self.assertFalse(gate5_from_receipt(dict(doc, fingerprint_schema=1), "c2").draft)
        self.assertFalse(gate5_from_receipt(dict(doc, engine=dict(commit="b"*40)), "c1").draft)
        ref = m["controls"]["reference"]
        ref["afd_stats"] = dict(server_model="different")
        self.assertFalse(gate5_from_receipt(doc, "c1").draft)
        del ref["afd_stats"]
        m["concurrency_stats"]["c2"].update(server_model="other")
        self.assertFalse(gate5_from_receipt(doc, "c2").draft)
        m["concurrency_stats"].clear()
        m["concurrency"].append(m["concurrency"][0])
        self.assertFalse(gate5_from_receipt(doc, "c2").draft)

    def test_counterfactual_requires_separate_trust(self):
        data = bundle()
        pt = data["sidecar"]["concurrency_points"]["c2"]
        pt["counterfactuals"] = dict(serial=dict(step_ms=12, trusted=True, counterfactual_status="verified"))
        pt["dual"]["dominant_constraint"] = "critical_path"
        text = ht.render_frame(gate5_from_bundle(data))
        self.assertIn("projected · serial 12.0 ms", text)
        self.assertIn("shadow constraint · critical path", text)
        pt["counterfactuals"]["serial"]["trusted"] = False
        self.assertNotIn("counterfactuals", shadow_bound(data))
        pt["counterfactuals"]["serial"].update(trusted=True, counterfactual_status="unverified")
        self.assertNotIn("counterfactuals", shadow_bound(data))
        pt["counterfactuals"]["serial"].update(counterfactual_status="verified")
        pt["primal"]["replay_trivial_identity"] = True
        self.assertNotIn("counterfactuals", shadow_bound(data))

    def test_net_speedup_reverses_at_batch_and_requires_exact_control(self):
        m = paired()
        def comparison(run, concurrency):
            return matched_draft(dict(fingerprint_schema=2, engine=dict(commit="a"*40, precision="exact"),
                                      metrics=run), concurrency)

        self.assertEqual(comparison(m, 1)["speedup_x"], 2)
        self.assertEqual(comparison(m, 2)["speedup_x"], .5)
        self.assertIsNone(comparison(m, 8))
        for section, field, value in (("run_config", "parallel_slots", 3), ("run_config", "commit", "b"*40),
                                      ("run_config", "drafts_disabled", False), ("evidence", "raw_sha256", "1"*64),
                                      ("batch", "succeeded", 1), ("batch", "agg_method", "decode"),
                                      ("batch", "parallel_slots", 8),
                                      ("batch", "agg_tok_s", 12), ("batch", "total_out_tokens", 44),
                                      ("stream", "verified_stream", False), ("stream", "request_sha256", "c"*64),
                                      ("stream", "framed_sha256", "c"*64)):
            bad = deepcopy(m)
            ref = bad["controls"]["reference"]
            level = ref["concurrency"][0]
            row = level if section == "batch" else level["stream_evidence"][0] if section == "stream" else ref[section]
            row[field] = value
            with self.subTest(field=field):
                self.assertIsNone(comparison(bad, 2))
        del m["controls"]["reference"]["concurrency"]
        self.assertIsNone(comparison(m, 2))
        m["undrafted_control"] = "absent"
        self.assertIsNone(comparison(m, 1))

    def test_tabs_independent_of_view_and_legacy_json(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "replay.json"
            path.write_bytes(line(bundle()))
            args = build_parser().parse_args(["monitor", "--replay", str(path), "--color", "none", "--width", "96"])
            self.assertIsNone(args.tab)
            self.assertIsNone(args.eval)
            with patch.object(sys, "stdin", Terminal()), patch.object(sys, "stdout", Terminal()), patch.dict(
                    os.environ, TERM="xterm"), patch.object(monitor, "_TerminalSession") as session:
                term = session.return_value.__enter__.return_value
                term.stop_requested = False
                term.read_key.side_effect = ["g", "v", "g", "q"]
                result = monitor.run_monitor_cmd(args)
                frames = [c.args[0] for c in term.paint.call_args_list]
            self.assertNotIn("gate5", result)
            self.assertNotIn("gate5 v3", frames[0])
            self.assertIn("gate5 v3", frames[1])
            self.assertEqual(frames[1], frames[2])
            self.assertNotIn("gate5 v3", frames[3])
            self.assertIn("events", frames[3])
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["monitor", "--tab", "gate5", "--replay", str(path), "--json"]), 0)
            self.assertEqual(json.loads(output.getvalue())["gate5"]["bound"]["status"], "shadow_only")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["monitor", "--tab", "gate5", "--replay", str(path), "--model", "other",
                                       "--color", "truecolor", "--no-tui"]), 0)
            self.assertIn("requested model does not match", output.getvalue())
            self.assertNotIn("\x1b", output.getvalue())
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["monitor", "--tab", "gate5", "--replay", str(path), "--width", "40"]), 0)
            self.assertIn("resize", output.getvalue())
            for raw in (b'{"metrics":{},"metrics":{}}', b'{"metrics":{"n":1e10000}}', b'{"metrics":{"n":NaN}}'):
                path.write_bytes(raw)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["monitor", "--tab", "gate5", "--replay", str(path), "--json"]), 21)


class TestEvidenceFrames(unittest.TestCase):
    def check_grid(self, obj, checksum):
        # Exact, LF-terminated, space-padded 96x22 goldens without shipping generated files.
        layout = ht.layout_gate5_canvas if isinstance(obj, ht.DagOccupancyData) else ht.layout_eval_canvas
        plain = ht.render_frame(obj, output_format="plain")
        rows = plain.splitlines()
        padded = "".join(row.ljust(96) + "\n" for row in rows)
        self.assertEqual(hashlib.sha256(padded.encode("utf-8")).hexdigest(), checksum)
        self.assertEqual(len(rows), 22)
        self.assertTrue(all(len(r) <= 96 for r in rows))
        self.assertTrue(all("SYNTH" in rows[i] for i in (0, 2, 20)))
        self.assertNotIn("\x1b", plain)
        audit = ht.audit_canvas(layout(obj))
        self.assertTrue(audit["ok"], audit["issues"])
        lane, = audit["lanes"]
        self.assertEqual((lane["x0"], lane["n"], lane["cols"]), (10, 60, 60))
        for theme in ("dark", "light"):
            for mode in ("none", "16", "256", "truecolor"):
                ansi = ht.render_frame(obj, theme=theme, color_mode=mode)
                self.assertEqual(ht.ANSI_RE.sub("", ansi), plain)
            svg = ht.render_frame(obj, theme=theme, output_format="svg")
            ET.fromstring(svg)
            self.assertIn("SYNTH", svg)
        for w, h in ((72, 16), (80, 18), (96, 20), (104, 22)):
            audit = ht.audit_canvas(layout(obj, width=w, height=h, show_help=True), expected_w=w, expected_h=h)
            self.assertTrue(audit["ok"], audit["issues"])
            rendered = ht.render_frame(obj, width=w, height=h)
            self.assertIn("guards", rendered)
            self.assertEqual(len(rendered.splitlines()), h)
            self.assertTrue(all(len(row) <= w for row in rendered.splitlines()))
        self.assertIn("resize", ht.render_frame(obj, width=48, height=11))

    def test_golden_96x22_eval_and_gate5(self):
        goldens = {
            7: "4c32fa7fccd9404b9a9194964a274283e52c91247f618675f2d006ea3fa60350",
            9: "81e85aa902dd4ca747dcf8f7037bf3ad9d9b11f1f6c61b167225ba5c084a1bdc",
            12: "04e4a779b2eda744716001a706e65f2a403721d71676f93dce9b1f737dabdfce",
        }
        session = ht.EvalHorizonSession()
        for e in events():
            session.handle_event(e)
            if e["seq"] in goldens:
                with self.subTest(seq=e["seq"]):
                    self.check_grid(session.state, goldens[e["seq"]])
        self.check_grid(gate5_from_bundle(bundle()), "bd3000474223e17eee0395ba9bd8fbb67da206f08ca694188970539ddd6d6e42")

    def test_sim_marker_and_external_labels(self):
        data = bundle()
        data.update(synthetic=False, simulated=True, model_id="π<&\u2801界\u0308" * 40)
        data["sidecar"] = None
        d = gate5_from_bundle(data)
        text = ht.render_frame(d)
        self.assertTrue(all("SIM" in text.splitlines()[i] for i in (0, 2, 20)))
        self.assertNotRegex(text, r"[\u2801界\u0308]")
        self.assertTrue(ht.audit_canvas(ht.layout_gate5_canvas(d))["ok"])
        ET.fromstring(ht.render_frame(d, output_format="svg"))


if __name__ == "__main__":
    unittest.main()
