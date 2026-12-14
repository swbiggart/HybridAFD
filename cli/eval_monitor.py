# SPDX-License-Identifier: Apache-2.0
"""Read cumulative evaluation events without opening referenced files.

Stage 2 uses stage2_holm_family or the shared holm_family. The reference
repeat checks the noise floor. Only matched outcomes contribute to vs_base.
"""
from __future__ import annotations

import dataclasses
import os
import stat
import sys
import time
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from cli.errors import HybridAFDError
from cli.eval_progress import (
    EVENTS, MAX_BYTES, parse_event, validate, verify_adjustment, verify_direction, verify_interval, verify_probability,
)
from cli.schemas import EVAL_PROGRESS_SCHEMA


def _check(ok):
    if not ok:
        raise ValueError("inconsistent evaluation history")


def progress(e):
    if e.get("stage") == 1:
        return e.get("prompts_done", 0), e.get("prompts_total", 0)
    if e.get("event") == "s2_suite_done":
        return e["n"], e["n"]
    return e.get("done", 0), e.get("total", 0)


def paired_count(e):
    """vs_base is emitted only for matched items. Some writers also give n_paired."""
    return e.get("n_paired", progress(e)[0]) if e.get("vs_base") else None


def _timestamp(e):
    return datetime.strptime(e["ts_utc"], "%Y-%m-%dT%H:%M:%SZ")


def _origin(e):
    hw = e.get("hardware") if isinstance(e.get("hardware"), dict) else {}
    if any(x.get("synthetic") is True or x.get("source") == "synthetic" for x in (e, hw)):
        return "SYNTH"
    if any(x.get("simulated") is True or x.get("sim") is True or x.get("source") == "sim" for x in (e, hw)):
        return "SIM"
    return ""


@dataclasses.dataclass
class EvalHorizonState:
    run: dict = dataclasses.field(default_factory=dict)
    final: dict = dataclasses.field(default_factory=dict)
    configs: dict = dataclasses.field(default_factory=dict)
    snapshots: dict = dataclasses.field(default_factory=dict)
    traces: dict = dataclasses.field(default_factory=dict)
    starts: dict = dataclasses.field(default_factory=dict)
    hardware: dict = dataclasses.field(default_factory=dict)
    flags: dict = dataclasses.field(default_factory=dict)
    pairs: dict = dataclasses.field(default_factory=dict)
    eliminated: dict = dataclasses.field(default_factory=dict)
    stage: int = 1
    config: str = ""
    suite: str | None = None
    seq: int = -1
    bad: int = 0
    gaps: int = 0
    unknown: int = 0
    resets: int = 0
    stale_s: float | None = None
    paused: bool = False
    eof: bool = False
    partial: bool = False
    origin: str = ""
    source: str = "replay"
    following: bool = True

    @property
    def key(self):
        return self.stage, self.config, self.suite

    @property
    def current(self):
        return self.snapshots.get(self.key, {})

    @property
    def hw(self):
        return self.hardware.get(self.key[:2], {})

    @property
    def flag(self):
        return self.flags.get(self.key[:2]) or self.flags.get((None, None), {})

    def family(self, stage):
        # Combined streams declare both families. Single-stage streams use holm_family.
        if stage == 2 and "stage2_holm_family" in self.run:
            return self.run["stage2_holm_family"]
        return self.run.get("holm_family", {})

    def repeat(self):
        if "reference_repeat" in self.run:
            return self.run["reference_repeat"]
        if "stage2_holm_family" not in self.run and not any(s == 1 for s, _ in self.configs):
            return self.run.get("floor")
        return None

    def roster(self):
        ids = self.run.get("roster", [])
        qc = self.repeat()
        if self.stage == 2 and qc and qc not in ids and (2, qc) in self.configs:
            return [*ids, qc]
        return ids

    def closed(self, stage):
        n = self.family(stage).get("m", 0)
        return n > 0 and len(self.pairs.get(stage, {})) == n - self.eliminated.get(stage, 0)

    def unmeasured(self, config, suite=None):
        """Only the selected stage can establish that a twin's distinguishing path ran."""
        twin = self.configs.get((self.stage, config), {}).get("twin_of")
        row = self.snapshots.get((self.stage, config, suite or self.suite), {})
        exercised = row.get("exercised")
        if twin and not (isinstance(exercised, dict) and exercised.get("int8_prefill") is True):
            return twin
        return None

    def eta(self):
        """Estimate only the active cumulative series, in emitter time."""
        row = self.current
        done, total = progress(row)
        if not done or done >= total or self.final or row["event"].endswith("_done"):
            return None
        n0, t0 = self.starts[self.key]
        seconds = (_timestamp(row) - t0).total_seconds()
        if done > n0 and seconds > 0:
            return round((total - done) * seconds / (done - n0))
        return None

    def summary(self):
        return dict(
            ok=True, mode="eval", event_schema=EVAL_PROGRESS_SCHEMA,
            run=self.run or None, run_done=self.final or None, seq=self.seq, stage=self.stage,
            config=self.config or None, suite=self.suite, origin=self.origin or None,
            current=self.current or None, snapshots=list(self.snapshots.values()),
            configurations=list(self.configs.values()), eta_s=self.eta(), hw=self.hw or None,
            flags=list(self.flags.values()), gaps=self.gaps, bad=self.bad, unknown=self.unknown,
            resets=self.resets, stale_s=self.stale_s, eof=self.eof, partial=self.partial,
            families=[dict(stage=i, family=self.family(i), complete=self.closed(i),
                           eliminated_hypotheses=self.eliminated.get(i, 0),
                           received=len(self.pairs.get(i, {})),
                           pairs=list(self.pairs[i].values()) if self.closed(i) else [])
                      for i in (1, 2) if i in self.pairs or any(s == i for s, _ in self.configs)],
        )


class EvalHorizonSession:
    """Fold one validated stream. Ordinals and cumulative snapshots never sum across polls."""

    def __init__(self):
        self.state = EvalHorizonState()

    def handle_event(self, evt: Mapping[str, Any]) -> None:
        event = dict(evt)
        validate(event)
        self.accept(event)

    def accept(self, e):
        """Accept a record from parse_event. Check cross-record invariants before mutation."""
        st = self.state
        kind, seq, stage, cfg = (e[k] for k in ("event", "seq", "stage", "config"))
        _check(not st.final and seq > st.seq)
        if not st.run:
            _check(seq == 0 and kind == "run_start")
            repeat = e.get("reference_repeat")
            _check(repeat is None or isinstance(repeat, str) and repeat and repeat != e["base"])
            st.run = e
            st.config = e["base"]
        else:
            _check(kind != "run_start" and st.run["run_id"] == e["run_id"])
        if kind not in EVENTS:
            st.unknown += 1
        else:
            _check(cfg is None or cfg in st.run["roster"] or stage == 2 and cfg == st.repeat())
            key = stage, cfg
            if kind == "config_start":
                _check(key not in st.configs and e["twin_of"] != cfg)
                _check((e["role"] == "base") == (cfg == st.run["base"]))
                if stage != 2 or cfg != st.repeat():
                    _check((e["role"] == "floor") == (cfg == st.run["floor"]))
                if stage == 2:
                    sizes = {r["id"]: r["n"] for r in st.run["suites"]}
                    _check(all(sizes.get(r["id"]) == r["n"] for r in e["suites"]))
                st.configs[key] = e
                if st.following:
                    st.stage, st.config = key
                    st.suite = None if stage == 1 else e["suites"][0]["id"]
            elif kind.startswith(("s1_", "s2_")):
                self._snapshot(e)
            elif kind == "pairwise":
                self._pairs(e)
            elif kind == "hw":
                st.hardware[key] = e
            elif kind == "flag":
                st.flags[key] = e
            elif kind == "run_done":
                st.final = e
            badge = _origin(e)
            if badge and st.origin != "SYNTH":
                st.origin = badge
        st.gaps += seq - st.seq - 1
        st.seq = seq

    def _snapshot(self, e):
        st = self.state
        stage, cfg = e["stage"], e["config"]
        suite = e["suite"] if stage == 2 else None
        key = stage, cfg, suite
        meta = st.configs.get(key[:2], {})
        prev = st.snapshots.get(key)
        done, total = progress(e)
        if prev:
            n, limit = progress(prev)
            _check(not prev["event"].endswith("_done") and n <= done and limit == total)
        if stage == 1:
            _check(meta.get("positions_total", e["positions_total"]) == e["positions_total"])
            if prev:
                _check(prev["positions_done"] <= e["positions_done"] and prev["positions_total"] == e["positions_total"])
            if not e["interim"]:
                _check(done == total and e["positions_done"] == e["positions_total"])
            sample = (e["kl_lb_mean"], (e["floor"] or {}).get("kl_lb_mean"), e["n_eff"], e["floor_verdict"])
        else:
            _check(any(r["id"] == suite and r["n"] == total for r in meta.get("suites", st.run["suites"])))
            _check(not prev or not prev.get("scored") or e["event"] == "s2_suite_done" or e["scored"])
            vs = e.get("vs_base")
            if vs:
                verify_probability(vs["base_only"], vs["cand_only"], vs["mcnemar_p_raw"])
                paired = paired_count(e)
                _check(type(paired) is int and paired == done and cfg != st.run["base"])
                base = st.snapshots.get((2, st.run["base"], suite))
                if base and e["event"] == base["event"] == "s2_suite_done":
                    _check(base["passes"] == e["passes"] + vs["base_only"] - vs["cand_only"])
                    if "item_ids_sha256" in base and "item_ids_sha256" in e:
                        _check(base["item_ids_sha256"] == e["item_ids_sha256"])
                if e.get("delta_ci95_pp") is not None:
                    verify_interval(vs["base_only"], vs["cand_only"], paired, e["delta_ci95_pp"])
                delta = e.get("delta_pp")
                if delta is not None:
                    _check(type(delta) in (int, float) and abs(delta - 100 * (vs["cand_only"] - vs["base_only"]) / done) < 1e-5)
            elif e.get("n_paired") is not None:
                _check(type(e["n_paired"]) is int and e["n_paired"] == 0)
            if e["event"] == "s2_progress":
                _check(e.get("p_holm") is None)
                ci = e.get("delta_ci95_pp")
                if ci is not None:
                    _check(vs and isinstance(ci, list) and len(ci) == 2 and
                           all(type(n) in (int, float) for n in ci) and -100 <= ci[0] <= ci[1] <= 100)
            sample = (e.get("passes"), e.get("wilson95"), vs)
        if not prev:
            # The first suite starts with the config. Later suites may have long gaps.
            if meta and (stage == 1 or meta["suites"][0]["id"] == suite):
                st.starts[key] = (0, _timestamp(meta))
            else:
                st.starts[key] = (done, _timestamp(e))
        st.snapshots[key] = e
        if total and done:
            # Bound storage even for per-item streams. Keep only the newest observation
            # in each of the 60 display columns. Never interpolate missing observations.
            st.traces.setdefault(key, {})[(done * 60 - 1) // total] = (done, sample)
        if st.following:
            st.stage, st.config, st.suite = key

    def _pairs(self, e):
        st = self.state
        stage, family = e["stage"], e["family"]
        plan = st.family(stage)
        skipped = family.get("eliminated_hypotheses", 0)
        _check(all(family[k] == plan.get(k) for k in ("id", "m")))
        _check(st.eliminated.get(stage, skipped) == skipped)
        received = st.pairs.get(stage, {})
        batch = {}
        for p in e["pairs"]:
            contrast = frozenset((p["a"], p["b"]))
            _check(contrast <= set(st.run["roster"]))
            if stage == 1:
                _check(st.run["base"] not in contrast)
                ci = p.get("delta_prompt_eq_ci95")
                if ci is not None:
                    _check(isinstance(ci, list) and len(ci) == 2 and
                           all(type(n) in (int, float) for n in ci) and ci[0] <= ci[1])
                for member in contrast:
                    snap = st.snapshots.get((1, member, None), {})
                    if snap.get("event") == "s1_config_done":
                        _check(p["a_wins"] + p["b_wins"] + p["ties"] <= snap["prompts_done"])
                if p["verdict"] == "clears_holm":
                    _check(ci and ((ci[1] < 0 and p["a_wins"] > p["b_wins"])
                                   or (ci[0] > 0 and p["b_wins"] > p["a_wins"])))
                key = contrast
            else:
                key = p["b"], p["suite"]
                _check(p["a"] == st.run["base"] and p["b"] != st.repeat())
                row = st.snapshots.get((stage, *key), {})
                vs = row.get("vs_base")
                _check(vs and row["event"] == "s2_suite_done" and p["a_wins"] == vs["base_only"]
                       and p["b_wins"] == vs["cand_only"] and p["p_raw"] == vs["mcnemar_p_raw"]
                       and p["ties"] + p["a_wins"] + p["b_wins"] == row["n"]
                       and abs(p["delta_pp"] - 100 * (p["b_wins"] - p["a_wins"]) / row["n"]) < 1e-5)
                verify_direction(p["delta_pp"], row.get("delta_ci95_pp"), p["verdict"], p["p_holm"])
            verify_probability(p["a_wins"], p["b_wins"], p["p_raw"])
            _check(key not in received and key not in batch)
            batch[key] = p
        _check(len(received) + len(batch) <= plan["m"] - skipped)
        if len(received) + len(batch) == plan["m"] - skipped:
            verify_adjustment([(p["p_raw"], p["p_holm"]) for p in (*received.values(), *batch.values())], plan["m"])
        st.eliminated[stage] = skipped
        st.pairs.setdefault(stage, {}).update(batch)

    def select(self, key):
        st = self.state
        if not st.run:
            return
        if key == "f":
            st.following = True
            latest = max((*st.configs.values(), *st.snapshots.values()), key=lambda e: e["seq"], default=None)
            if latest:
                st.stage, st.config = latest["stage"], latest["config"]
                st.suite = latest.get("suite") or (latest["suites"][0]["id"] if st.stage == 2 else None)
            return
        st.following = False
        if key == "s":
            st.stage = 3 - st.stage
            if st.config not in st.roster():
                st.config = st.run["base"]
        if key == "c":
            ids = st.roster()
            st.config = ids[(ids.index(st.config) + 1) % len(ids)] if st.config in ids else ids[0]
        if st.stage == 2:
            suites = [s["id"] for s in st.run["suites"]]
            if key == "n" and suites:
                st.suite = suites[(suites.index(st.suite) + 1) % len(suites)] if st.suite in suites else suites[0]
            elif st.suite not in suites:
                st.suite = next(iter(suites), None)
        else:
            st.suite = None


class EvalTail:
    """Byte-offset tail. The file may rotate or truncate between any two polls."""

    def __init__(self, path, *, stream=None, interval=0.5):
        self.path = os.fspath(path)
        self.stream = stream if stream is not None else getattr(sys.stdin, "buffer", sys.stdin)
        self.interval = interval
        self.identity = self.last = None
        self.session = EvalHorizonSession()
        self.offset = 0
        self.pending = self.anchor = self.prefix = b""
        self.discarding = self.more = False
        self.detached = False

    @property
    def state(self):
        return self.session.state

    def feed(self, chunk: bytes, now=None):
        """Frame by LF before decoding so a UTF-8 code point may straddle reads."""
        now = time.monotonic() if now is None else now
        accepted = []
        start = 0
        while start < len(chunk):
            end = chunk.find(b"\n", start)
            stop = len(chunk) if end < 0 else end + 1
            if not self.discarding:
                if len(self.pending) + stop - start > MAX_BYTES:
                    self.state.bad += 1
                    self.pending = b""
                    self.discarding = True
                else:
                    self.pending += chunk[start:stop]
                    if end >= 0 and self.pending.strip():
                        try:
                            e = parse_event(self.pending)
                            self.session.accept(e)
                            if e["event"] in EVENTS:
                                accepted.append(e)
                                self.last = now
                        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                            self.state.bad += 1
            if end >= 0:
                self.pending = b""
                self.discarding = False
            start = stop
        self.state.partial = bool(self.pending or self.discarding)
        self.state.stale_s = now - self.last if self.stale(now) else None
        return accepted

    def stale(self, now):
        return not self.state.final and self.last is not None and now - self.last > 3 * self.interval

    def _read(self):
        if self.path == "-":
            chunk = getattr(self.stream, "read1", self.stream.read)(65536)
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            if not chunk:
                self.state.eof = True
                if self.pending:
                    self.state.bad += 1
                    self.discarding = True
                    self.pending = b""
            self.more = bool(chunk)
            return chunk
        with open(self.path, "rb", opener=lambda p, f: os.open(p, f | getattr(os, "O_NONBLOCK", 0))) as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("expected a file")
            identity = info.st_dev, info.st_ino
            # A same-inode rewrite can already be longer than the old file by poll time.
            changed = (self.detached or self.identity != identity or info.st_size < self.offset
                       or file.read(len(self.prefix)) != self.prefix)
            file.seek(self.offset - len(self.anchor))
            if self.identity is not None and (changed or file.read(len(self.anchor)) != self.anchor):
                resets = self.state.resets + 1
                self.session.state = EvalHorizonState(resets=resets, source=self.state.source)
                self.last = None
                self.pending = self.anchor = self.prefix = b""
                self.discarding = False
                self.offset = 0
            self.identity = identity
            self.detached = False
            file.seek(self.offset)
            chunk = file.read(min(65536, info.st_size - self.offset))
            self.offset += len(chunk)
            self.prefix = (self.prefix + chunk)[:128]
            self.anchor = (self.anchor + chunk)[-128:]
            self.more = bool(chunk) and self.offset < info.st_size
            return chunk

    def poll(self, now=None):
        """Read at most 64 KiB. Drain while more is true for an initial snapshot."""
        try:
            chunk = self._read()
        except (OSError, ValueError) as exc:
            if isinstance(exc, FileNotFoundError) and self.identity is not None:
                # Rename and replacement need not be atomic. Hold the previous
                # snapshot, then rebuild from byte zero even if an inode is reused.
                self.detached = True
                self.more = False
                return self.feed(b"", now)
            raise HybridAFDError("ERR_CONFIG_NOT_FOUND", "Cannot read the evaluation stream.",
                                 fix="Use --eval with a readable JSONL file or - for stdin.") from exc
        return self.feed(chunk, now)
