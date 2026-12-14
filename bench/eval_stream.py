# SPDX-License-Identifier: Apache-2.0
"""A single sequencer for live and replayed quality runs."""
from __future__ import annotations

import json
import os
import sys
import stat
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from packages.eval_contracts import EVAL_PROGRESS_SCHEMA
from packages.eval_contracts.progress import MAX_BYTES, parse_event, validate


def hardware_block(source):
    """Only include explicitly supplied identity fields. Missing measurements stay unknown."""
    src = source or {}
    result = {key: src.get(key) for key in ("gpu", "mac", "link", "vram_gib", "mac_ram_gib")}
    for key in ("simulated", "gpu_count", "mac_count", "precision"):
        if key in src:
            result[key] = src[key]
    return result


def relative_artifact(path, root):
    p = Path(path).resolve(strict=True)
    if not p.is_file():
        raise ValueError("expected a completed artifact")
    return p.relative_to(root).as_posix()


def owner_sample(path, run_id, stage, config, now):
    """Read one atomically replaced v1 hardware event. Never reuse another job's verdict."""
    if not config:
        return {}
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return {}
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("hardware sample must be a regular file")
        row = parse_event(os.read(fd, MAX_BYTES + 1))
    finally:
        os.close(fd)
    if (row.get("synthetic") or row["event"] != "hw" or row["run_id"] != run_id
            or row["stage"] != stage or row["config"] != config):
        return {}
    when = datetime.strptime(row["ts_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return row if 0 <= (now - when).total_seconds() < 3 else {}


class Progress:
    """One new, append-only file per run, or an exclusive stream on stdout.

    Hardware samples come from the measurement owner. A heartbeat without a sample
    announces liveness only. No previous guard verdict is carried forward.
    """
    def __init__(self, target, *, root=None, run_id=None, sample=None, sample_path=None):
        self.root = Path(root or (Path.cwd() if str(target) == "-" else Path(target).parent)).resolve()
        self.target = str(target)
        self.run_id = run_id or uuid.uuid4().hex
        self.sample = sample
        self.sample_path = Path(sample_path) if sample_path else None
        if self.sample_path and (sample is not None or self.sample_path.resolve() == Path(target).resolve()):
            raise ValueError("hardware samples require a separate source")
        self.seq = 0
        self.stage = self.config = self.family = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._err = None
        self._fd = None
        self._open = False
        self._done = False

    def __enter__(self):
        if self.target != "-":
            self._fd = os.open(self.target, os.O_APPEND | os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        self._open = True
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.seq and not self._done:
                status = "aborted" if exc_type is KeyboardInterrupt else "failed"
                self.finish(status=status, reason="incomplete run")
        finally:
            self._stop.set()
            if self._thread:
                self._thread.join()
            if self._fd is not None:
                os.close(self._fd)
            self._open = False

    def _line(self, event, stage, config, fields):
        doc = dict(schema=EVAL_PROGRESS_SCHEMA, event=event, run_id=self.run_id,
                   ts_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   seq=self.seq, stage=stage, config=config)
        if doc.keys() & fields.keys():
            raise ValueError("event envelope override")
        doc.update(fields)
        if not validate(doc):
            raise ValueError("unknown event")
        return (json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()

    def _write(self, event, stage, config, fields):
        if not self._open or self._done or (self.seq == 0) != (event == "run_start"):
            raise ValueError("invalid progress event sequence")
        if self._err is not None and event != "run_done":
            raise RuntimeError("evaluation heartbeat failed") from self._err
        line = self._line(event, stage, config, fields)
        if len(line) > MAX_BYTES:
            raise ValueError("event exceeds 8 KiB")
        if self._fd is None:
            stream = getattr(sys.stdout, "buffer", None)
            if stream is None:
                sys.stdout.write(line.decode())
                sys.stdout.flush()
            else:
                if stream.write(line) != len(line):
                    raise OSError("incomplete progress write")
                stream.flush()
        elif os.write(self._fd, line) != len(line):
            raise OSError("incomplete progress write")
        self.seq += 1

    def start(self, **plan):
        with self._lock:
            self._write("run_start", None, None, plan)
            self.family = plan["holm_family"]
            self.roster = tuple(plan["roster"])
            self.secondary = plan.get("stage2_holm_family", self.family)
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    def _heartbeat(self):
        try:
            while not self._stop.wait(1.0):
                self._hardware_tick()
        except Exception as exc:
            self._err = exc

    def _hardware_tick(self):
        with self._lock:
            stage, config = self.stage, self.config
        if self.sample_path:
            sample = owner_sample(self.sample_path, self.run_id, stage, config, datetime.now(timezone.utc))
        else:
            sample = self.sample() if self.sample else {}
            if sample.get("synthetic"):
                sample = {}
        fields = {k: sample.get(k) for k in ("swap_used_mb", "vram_used_gib", "vram_total_gib",
                                             "mac_wired_gib", "mac_wired_cap_gib", "tok_s", "drafter_mode")}
        mb = fields["swap_used_mb"]
        fields["swap_status"] = "NOT_VERIFIED" if mb is None else "PASS" if mb == 0 else "FAIL"
        with self._lock:
            if (stage, config) != (self.stage, self.config):
                return
            self._write("hw", stage, config, fields)
            if mb is not None and mb > 0:
                self._write("flag", stage, config, dict(kind="swap", severity="fault", at=self.seq - 1,
                                                          text="Mac swap increased during evaluation"))
                raise RuntimeError("nonzero Mac swap sample")

    def config_start(self, stage, config, **fields):
        with self._lock:
            if config not in self.roster:
                raise ValueError("configuration outside frozen roster")
            self._write("config_start", stage, config, fields)
            self.stage, self.config = stage, config

    def emit(self, event, **fields):
        if event not in ("hw", "flag", "s1_progress", "s1_config_done", "s2_progress", "s2_suite_done"):
            raise ValueError("not a snapshot event")
        with self._lock:
            self._write(event, self.stage, self.config, fields)

    def pairwise(self, stage, rows, *, eliminated_hypotheses=0):
        """Split only *after* computing over the complete declared family."""
        plan = self.family if stage == 1 else self.secondary
        if (type(eliminated_hypotheses) is not int or eliminated_hypotheses < 0
                or (stage != 2 and eliminated_hypotheses) or len(rows) + eliminated_hypotheses != plan["m"]):
            raise ValueError("incomplete comparison family")
        family = {k: plan[k] for k in ("id", "m")}
        if eliminated_hypotheses:
            family["eliminated_hypotheses"] = eliminated_hypotheses
        with self._lock:
            chunk = []
            for row in rows:
                fields = dict(family=family, pairs=[*chunk, row])
                if len(self._line("pairwise", stage, None, fields)) > MAX_BYTES and chunk:
                    self._write("pairwise", stage, None, dict(family=family, pairs=chunk))
                    chunk = []
                chunk.append(row)
            if chunk:
                self._write("pairwise", stage, None, dict(family=family, pairs=chunk))

    def finish(self, *, status="ok", reason=None, reports=()):
        self._stop.set()
        if self._thread:
            self._thread.join()
        if self._err:
            status, reason = "failed", "hardware sampling failed"
        paths = [relative_artifact(p, self.root) for p in reports]
        with self._lock:
            self._write("run_done", None, None, dict(status=status, reason=reason, report_paths=paths))
            self._done = True
        if self._err:
            raise RuntimeError("evaluation heartbeat failed") from self._err
