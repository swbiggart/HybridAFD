# SPDX-License-Identifier: Apache-2.0
"""Read-only Gate 5 diagnostics. A bound can explain a measurement, never certify it."""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Mapping

from cli.plan_evidence import evidence_label as _origin, matched_draft, receipt_label, same_model as _same_model
from cli.schemas import BENCHMARK_SCHEMA, STANDALONE_BASELINE_SCHEMA


def _obj(v):
    return v if isinstance(v, Mapping) else {}


def _text(v):
    return v if isinstance(v, str) and v.strip() and v == v.strip() and v.isprintable() else None


def _num(v, *, signed=False):
    # Includes uint64 counters but excludes booleans, infinities and overflow operands.
    return v if type(v) in (float, int) and abs(v) <= 2**64 - 1 and (signed or v >= 0) else None


def _count(v):
    return v if type(v) is int and 0 <= v < 2**64 else None


def _sum(*args):
    return sum(args) if None not in args else None


@dataclasses.dataclass
class DagOccupancyData:
    mode: str = "replay"
    paused: bool = False
    model: str | None = None
    rig: str = ""
    origin: str = ""
    concurrency: int | None = None
    telemetry_version: int | None = None
    schedule_family: str | None = None
    window_rows: float | None = None
    windows: int | None = None
    step_source: str = ""
    timers: dict = dataclasses.field(default_factory=dict)
    occupancy: dict = dataclasses.field(default_factory=dict)
    primary: str | None = None
    step_range_ms: tuple | None = None
    imbalance: dict = dataclasses.field(default_factory=dict)
    cache: dict = dataclasses.field(default_factory=dict)
    draft: dict = dataclasses.field(default_factory=dict)
    bound: dict = dataclasses.field(default_factory=dict)
    swap_mb: float | None = None
    issue: str = ""
    is_certification: bool = False

    def for_model(self, expected):
        if not expected or _same_model(self.model, expected):
            return self
        return DagOccupancyData(mode=self.mode, model=self.model, rig=self.rig, origin=self.origin,
                                issue="requested model does not match receipt").explain()

    def explain(self):
        self.occupancy = occupancy_from_stats(self.timers)
        self.primary = None
        shares = {"CUDA": self.occupancy["cuda_busy_pct"], "Metal": self.occupancy["mac_busy_pct"],
                  "wire proxy": self.occupancy["wire_share_pct"]}
        if None not in shares.values():
            maximum = max(shares.values())
            names = [k for k, v in shares.items() if v == maximum and v > 0]
            self.primary = names[0] if len(names) == 1 else None
        return self


def occupancy_from_stats(stats: Mapping) -> dict:
    """Shares are concurrent work over step time. The serial bubble is not hidden time."""
    step = _num(stats.get("step_ms"))
    local, rpc, gpu = (_num(stats.get(k)) for k in ("local_ms", "rpc_ms", "gpu_ms"))

    def share(ms):
        if not step or ms is None:
            return None
        ratio = ms / step * 100
        return round(ratio, 2) if math.isfinite(ratio) else None

    return dict(cuda_busy_pct=share(local), mac_busy_pct=share(gpu),
                wire_share_pct=share(max(0, rpc - gpu) if None not in (gpu, rpc) else None),
                serial_bubble_ms=round(max(0, local + rpc - step), 3) if step and None not in (local, rpc) else None)


_TIMERS = {
    "us_l0_to_k": "l0_to_k_ms", "us_upper_total": "upper_total_ms", "us_rtx_upper_only": "rtx_upper_only_ms",
    "us_lm_head": "lm_head_ms", "us_dspark": "dspark_ms", "us_wire_rtt": "wire_rtt_sum_ms",
    "us_mac_gpu": "mac_gpu_sum_ms", "us_overlap_saved": "overlap_saved_ms",
}
_PREFILL = ("prefill_calls", "prefill_rpcs", "prefill_rpc_calls", "us_prefill_lower", "us_prefill_upper_rtx",
            "us_prefill_mac_rpc")
_ACTIVITY = ("prompt_tokens_total", "cached_tokens_total", "draft_tokens_proposed", "draft_tokens_accepted")
_COUNTERS = (*_TIMERS, *_PREFILL, *_ACTIVITY, "window_calls", "window_rows", "us_mac_wall", "us_recv_blocked",
             "pingpong_calls", "dspark_calls", "decode_rpc_calls", "rpc_calls", "rpc_rows", "calls", "rows",
             "generation_tokens_total", "decode_rounds_total")
_IDENTITY = ("model", "model_id", "family", "server_model", "schedule_family", "telemetry_version", "local_layers",
             "local_mask", "remote_layers", "quant", "local_quant", "remote_quant", "execution_topology",
             "active_drafter", "drafter_mode", "local_layer_mask", "model_type", "stats_schema", "total_layers")


def _timers(raw, windows):
    """Use either per-window milliseconds or cumulative decode microseconds, never both."""
    def read(us):
        ms = _TIMERS[us]
        if us in raw:
            val = _count(raw[us])
            if ms in raw or val is None or not windows:
                raise ValueError("invalid or duplicate timer " + us)
            return val / (1000 * windows)
        if ms in raw and raw[ms] is not None and _num(raw[ms]) is None:
            raise ValueError("invalid timer " + ms)
        return _num(raw.get(ms))

    low, upper, cuda, lm, draft, rpc, gpu, saved = map(read, _TIMERS)
    if None not in (upper, cuda) and upper < cuda:
        raise ValueError("upper timer below CUDA")
    if None not in (rpc, gpu) and rpc < gpu:
        raise ValueError("RPC timer below Metal")
    return dict(step_ms=_sum(low, upper, lm, draft), local_ms=_sum(low, cuda, lm, draft),
                rpc_ms=rpc, gpu_ms=gpu, overlap_saved_ms=saved,
                exposed_ms=upper - cuda if None not in (upper, cuda) else None)


def _usage(out, raw, draft=None):
    offered, kept = _count(raw.get("draft_tokens_proposed")), _count(raw.get("draft_tokens_accepted"))
    if draft and "draft_tokens_proposed" not in raw and "draft_tokens_accepted" not in raw:
        offered, kept = _count(draft.get("proposed")), _count(draft.get("accepted"))
    mode = _text(raw.get("active_drafter")) or _text(raw.get("drafter_mode"))
    if mode:
        out.draft["mode"] = mode
    if offered and kept is not None and kept <= offered and mode not in ("none", "off"):
        out.draft.update(accepted=kept, proposed=offered, acceptance_pct=round(100 * kept / offered, 2))
    elif offered or kept:
        out.issue = out.issue or "inconsistent draft counters"
    total, cached = _count(raw.get("prompt_tokens_total")), _count(raw.get("cached_tokens_total"))
    if total and cached is not None and cached <= total:
        out.cache = dict(cached=cached, total=total, unit="tokens")
    elif cached:
        out.issue = out.issue or "inconsistent prompt counters"


def _completed_requests(series, delta):
    """Use the server's completed-request meters in pairs, never mixed with native counters."""
    for names in (_ACTIVITY[:2], _ACTIVITY[2:]):
        if any(k in delta for k in names):
            continue
        rows = [[_count(_obj(s.get("metrics")).get(k)) for k in names] for s in series]
        if any(None in row for row in rows) or any(a > b or c > d for (a, c), (b, d) in zip(rows, rows[1:])):
            continue
        for k, before, now in zip(names, rows[0], rows[-1]):
            delta[k] = now - before


def _imbalance(out, series):
    """Compare GPU time per call only across the same uninterrupted rank set."""
    snapshots = [sample["workers"] for sample in series]
    workers = snapshots[-1]
    if len(workers) < 2 or any(row.keys() != workers.keys() for row in snapshots):
        return
    costs = []
    for rank in workers:
        rows = [_obj(snapshot[rank]) for snapshot in snapshots]
        if any(r.get("worker_pid") != rows[0].get("worker_pid") for r in rows):
            return
        counters = [(_count(r.get("moe_calls")), _count(r.get("total_gpu_us"))) for r in rows]
        if any(None in pair for pair in counters) or any(a > b or c > d for (a, c), (b, d) in zip(counters, counters[1:])):
            return
        calls, gpu = (end - start for start, end in zip(counters[0], counters[-1]))
        if not calls or not gpu:
            return
        costs.append(gpu / calls)
    out.imbalance = dict(ranks=len(costs), min_gpu_us=min(costs), max_gpu_us=max(costs),
                         spread_pct=100 * (max(costs) / min(costs) - 1))


def live_gate5(samples, base, *, interval, concurrency, expected=(), swap=None):
    """Validate every tick of the very same baseline used by the monitor's moving average."""
    latest = samples[-1]
    raw = _obj(latest["stats"])
    model = _text(raw.get("model")) or _text(raw.get("model_id")) or _text(raw.get("server_model"))
    out = DagOccupancyData(mode="live", model=model, origin=_origin(raw), concurrency=_count(concurrency) or None,
                           schedule_family=_text(raw.get("schedule_family")),
                           telemetry_version=_count(raw.get("telemetry_version")), swap_mb=_num(swap))
    out.bound = dict(status="occupancy_only", reason="live counters only")
    if not raw or not latest["stats_ok"]:
        out.issue = "missing or invalid stats"
    elif not model or (expected and model not in expected):
        out.issue = "model identity missing or mismatched"
    elif not base or not base.get("stats"):
        out.issue = "need two decode samples" if len(samples) < 2 else "reset, duplicate poll or missing baseline"
    else:
        series = [s for s in samples if s["t"] >= base["t"]]
        timer_range = []
        unwound = False
        try:
            for sample in series:
                for data in (_obj(sample.get("stats")), _obj(sample.get("health"))):
                    for key in ("model", "model_id", "server_model"):
                        if key in data and (not _text(data[key]) or data[key] not in (expected or (model,))):
                            raise ValueError("model identity missing or mismatched")
            for left, right in zip(series, series[1:]):
                prev, cur = _obj(left["stats"]), _obj(right["stats"])
                if not prev or not cur or not left["stats_ok"] or not right["stats_ok"]:
                    raise ValueError("missing stats")
                if not 0 < right["t"] - left["t"] <= 3 * interval:
                    raise ValueError("stale or duplicate poll")
                if any(prev.get(k) != cur.get(k) for k in _IDENTITY):
                    raise ValueError("model or configuration changed")
                if right["unwound_spike"] or left["unwound_spike"]:
                    raise ValueError("noisy prefill counters")
                if any(k in cur or k in prev for k in _TIMERS.values()):
                    raise ValueError("expected cumulative decode counters")
                delta = {}
                for k in _COUNTERS:
                    if k not in cur and k not in prev:
                        continue
                    a, b = _count(prev.get(k)), _count(cur.get(k))
                    if k == "us_overlap_saved" and a is not None and b is not None and b < a:
                        unwound = True
                        continue  # clamped derived counter can unwind
                    if a is None or b is None or b < a:
                        raise ValueError("missing, invalid or reset " + k)
                    delta[k] = b - a
                if not any(delta.get(k) for k in ("window_calls", "decode_rpc_calls", "calls", "decode_rounds_total")):
                    raise ValueError("idle or duplicate decode window")
                if any(delta.get(k) for k in _PREFILL):
                    raise ValueError("mixed or unverified prefill")
                if "window_calls" not in delta:
                    continue  # Zig or standalone: activity is measurable, step timers are not.
                if not any(k in delta for k in _PREFILL):
                    raise ValueError("mixed or unverified prefill")
                if not delta["window_calls"] or delta.get("window_rows", delta["window_calls"]) < delta["window_calls"]:
                    raise ValueError("stalled or invalid decode rows")
                tick = _timers(delta, delta["window_calls"])
                if not tick["step_ms"]:
                    raise ValueError("missing decode stage timers")
                timer_range.append(tick["step_ms"])
            if len(series) < 2 or series[-1] is not latest:
                raise ValueError("duplicate poll")
            first = base["stats"]
            delta = {k: raw[k] - first[k] for k in _COUNTERS if k in raw and raw[k] >= first[k]}
            if unwound:
                delta.pop("us_overlap_saved", None)
                out.issue = "overlap counter unwound · hidden time unavailable"
            if timer_range:
                out.windows = delta["window_calls"]
                out.timers = _timers(delta, out.windows)
                out.step_source = "stage sum"
            else:
                out.issue = "no decode stage timers · activity counters only"
            if len(timer_range) > 1:
                out.step_range_ms = min(timer_range), max(timer_range)
            if out.windows and delta.get("window_rows"):
                out.window_rows = delta["window_rows"] / out.windows
            _completed_requests(series, delta)
            _usage(out, dict(delta, active_drafter=raw.get("active_drafter"), drafter_mode=raw.get("drafter_mode")))
            if ("draft_tokens_proposed" not in delta and delta.get("dspark_calls")
                    and out.draft.get("mode") not in (None, "none", "off")
                    and _within(raw.get("drafter_accept_rate"), 1)):
                # C-ABI exposes the ratio but no proposed/accepted deltas. Keep its scope explicit.
                out.draft["lifetime_acceptance_pct"] = 100 * raw["drafter_accept_rate"]
            if any(k in delta for k in _PREFILL):
                _imbalance(out, series)
        except ValueError as exc:
            out.issue = str(exc)
    return out.explain()


def _yes(obj, *keys):
    return all(obj.get(k) is True for k in keys)


def _within(value, limit):
    return _num(value) is not None and value <= limit


def shadow_bound(bundle, *, embedded=False):
    """Join one explicit phase to a whole DAG report or an embedded compact summary.

    A detached production sidecar also needs the hardware and engine identity of its
    parent. The normalized offline transport may mark both sides synthetic instead.
    """
    def absent(why):
        return {"status": "occupancy_only", "reason": why}

    dag = _obj(bundle.get("sidecar"))
    if dag.get("missing_hardware_specs") or dag.get("status") == "missing_hardware_spec":
        return absent("missing hardware specs")
    if dag.get("schema") != "hybridafd.gate5_dag_bound.v1" or dag.get("status") != "ok":
        return absent("no sound DAG report")
    synthetic = bundle.get("synthetic") is True and dag.get("synthetic") is True
    if _count(dag.get("telemetry_version")) != 2 or _count(bundle.get("telemetry_version", 2 if synthetic else None)) != 2:
        return absent("needs telemetry v2")
    schedule = dag.get("schedule_family")
    if (schedule not in ("two_lane_intra_layer", "staggered_2mb_cabi")
            or schedule != bundle.get("schedule_family", schedule if synthetic else None)):
        return absent("schedule mismatch")
    phase = bundle.get("phase")
    if not _text(phase) or not re.fullmatch(r"c[1-9][0-9]{0,4}", phase):
        return absent("unknown phase")
    pt = _obj(dag.get("c1") if phase == "c1" else _obj(dag.get("concurrency_points")).get(phase))
    compact = dag.get("informational") is True and "dual" not in pt
    if not pt or (compact and not embedded):
        return absent("missing point or detached summary")
    for key in ("model_id", "receipt_id"):
        if not _text(bundle.get(key)) or dag.get(key, bundle[key] if compact else None) != bundle[key]:
            return absent("receipt or model mismatch")
    if not embedded:
        if synthetic:
            if bundle.get("publishable") is True or dag.get("publishable") is True:
                return absent("inconsistent origin")
        elif (_origin(bundle) != _origin(dag)
              or not all(_obj(bundle.get(k)) and bundle[k] == dag.get(k) for k in ("hardware", "engine"))):
            return absent("unverified sidecar identity")
    step = _num(_obj(bundle.get("timers")).get("step_ms"))
    measured = _num(pt.get("measured_step_ms"))
    rows = _num(bundle.get("window_rows"))
    if not step or not measured or abs(measured - step) > .00051:
        return absent("step mismatch")
    if not rows or rows < 1 or _count(pt.get("B_window_rows")) != round(rows):
        return absent("missing or mismatched window rows")
    proof = _obj(dag.get("soundness"))
    if (not _yes(proof, "all_component_floors_sound", "all_points_sound") or not _count(proof.get("points_evaluated"))
            or any(_count(proof.get(k, 0)) != 0 for k in ("inversions", "wire_floor_inversions", "mac_floor_inversions"))):
        return absent("unsound report")
    identity = _obj(dag.get("criterion1_stage_identity"))
    err = dag.get("criterion1_discrepancy_pct") if compact else identity.get("rel_err_pct")
    status = dag.get("criterion1_status") if compact else identity.get("status")
    if schedule == "staggered_2mb_cabi":
        if (status != "pass" or not _within(err, 1) or
                not compact and (not _yes(identity, "applicable", "within_1pct")
                                  or identity.get("schedule_family", schedule) != schedule
                                  or identity.get("telemetry_version", 2) != 2)):
            return absent("C=1 stage identity unverified")
        if phase == "c1" and "measured_step_ms" in identity:
            v = _num(identity.get("measured_step_ms"))
            if not v or abs(v - measured) > .001:
                return absent("C=1 stage measurement mismatch")
    elif status not in (None, "not_applicable_zig_no_stage_timers") or identity.get("applicable") is True:
        return absent("unexpected stage identity")
    else:
        err = None
    dual = pt if compact else _obj(pt.get("dual"))
    replay = pt if compact else _obj(pt.get("primal"))
    sound = pt if compact else _obj(pt.get("soundness"))
    floors = _obj(sound.get("component_floors"))
    if (not _yes(sound, "component_floors_sound", "dual_sound") or sound.get("dual_inversion") is not False
            or floors.get("wire_floor_inversion") or floors.get("mac_floor_inversion")
            or floors.get("component_floors_sound", True) is not True):
        return absent("unsound component or inversion")
    if not compact and (not _yes(sound, "measurement_present", "t_dual_le_t_primal")
                        or replay.get("schedule") != schedule):
        return absent("point identity or soundness failed")
    lb = _num(dual.get("t_dual_ms"))
    primal = _num(replay.get("t_primal_ms" if compact else "step_ms"))
    if not lb or not primal or lb > min(step, measured, primal):
        return absent("missing or inverted dual")
    terms = {}
    for key in ("cp", "cuda_cap", "wire_cap", "wire_tx_cap", "wire_rx_cap", "mac_cap"):
        value = dual.get(f"t_{key}_lb_ms")
        if value is not None and not _within(value, lb):
            return absent("invalid component floor")
        terms[key] = value
    if not compact:
        # Full reports combine per-bucket maxima. A weighted average can
        # exceed the largest average component by the published Jensen gap.
        required = ("cp", "mac_cap", "wire_tx_cap", "wire_rx_cap", "wire_cap")
        if schedule == "staggered_2mb_cabi":
            required += ("cuda_cap",)
        if any(not terms[k] for k in required):
            return absent("incomplete component floors")
        maximum = max(value for key, value in terms.items() if key != "wire_cap" and value is not None)
        reported = _num(dual.get("max_expected_component_ms", maximum))
        gap = _num(dual.get("jensen_mix_gap_ms", 0))
        if (reported is None or gap is None or abs(reported - maximum) > .00011
                or abs(lb - maximum - gap) > .00016):
            return absent("components do not explain the dual")
    se, ue = _num(replay.get("step_replay_err_pct")), _num(replay.get("upper_replay_err_pct"))
    result = dict(status="no_attribution", dual_ms=lb, primal_ms=primal, terms=terms, identity_err_pct=err,
                  step_err_pct=se, upper_err_pct=ue, reason="compact summary" if compact else "untrusted replay")
    constraint = _text(dual.get("dominant_constraint"))
    if constraint in ("critical_path", "wire_tx_capacity", "wire_rx_capacity", "mac_dram_capacity", "cuda_capacity"):
        result["dominant_constraint"] = constraint
    if (compact or replay.get("replay_gate_trusted") is not True or replay.get("replay_trivial_identity") is not False
            or replay.get("replay_status", "verified") != "verified" or not _within(se, 5) or not _within(ue, 5)
            or abs(primal - measured) > .05 * measured + .001):
        return result
    if "measured_upper_total_ms" in pt:
        upper, actual = _num(replay.get("upper_total_ms")), _num(pt["measured_upper_total_ms"])
        if upper is None or not actual or abs(upper - actual) > .05 * actual + .001:
            return result
    gap = _obj(pt.get("gap_attribution"))
    slacks = _obj(gap.get("resource_slacks_ms"))
    result["reason"] = "unverified gap"
    if (gap.get("decomposition_status") != "verified_2term" or gap.get("additive_2term") is not True
            or slacks.get("additive") is not False or _obj(dual.get("constraint_slacks_ms")).get("additive") is not False):
        return result
    for name, value in (("schedule_gap_ms", primal - lb), ("replay_residual_ms", measured - primal),
                        ("total_gap_ms", measured - lb)):
        if _num(gap.get(name), signed=True) is None or abs(gap[name] - value) > .0011:
            return result
    if abs(gap["schedule_gap_ms"] + gap["replay_residual_ms"] - gap["total_gap_ms"]) > .0011:
        return result
    result.update(status="shadow_only", reason="verified two-term gap", schedule_gap_ms=gap["schedule_gap_ms"],
                  replay_residual_ms=gap["replay_residual_ms"], total_gap_ms=gap["total_gap_ms"],
                  mac_slack_ms=_num(slacks.get("mac_slack_ms")))
    for name, alt in _obj(pt.get("counterfactuals")).items():
        if (isinstance(alt, dict) and alt.get("trusted") is True and alt.get("counterfactual_status") == "verified"
                and _num(alt.get("step_ms")) and _text(name) and proof.get("counterfactuals_trusted", True) is True):
            result.setdefault("counterfactuals", {})[name] = alt["step_ms"]
    return result


def gate5_from_bundle(bundle):
    """Normalized timers plus a detached, identity-bearing sidecar."""
    phase = bundle.get("phase")
    raw = _obj(bundle.get("timers"))
    dag = _obj(bundle.get("sidecar"))
    out = DagOccupancyData(model=_text(bundle.get("model_id")), origin=_origin(bundle, dag),
                           concurrency=int(phase[1:]) if _text(phase) and re.fullmatch(r"c[1-9][0-9]{0,4}", phase) else None,
                           window_rows=_num(bundle.get("window_rows")), step_source="observed",
                           schedule_family=_text(bundle.get("schedule_family", dag.get("schedule_family"))),
                           telemetry_version=_count(bundle.get("telemetry_version", dag.get("telemetry_version"))))
    if bundle.get("source") == "projected":
        out.issue = "projection · no measured step"
        out.step_source = "projected"
        return out.explain()
    out.timers = {k: _num(raw.get(k)) for k in ("step_ms", "local_ms", "rpc_ms", "gpu_ms", "overlap_saved_ms", "exposed_ms")}
    if not out.model or not out.concurrency:
        out.issue = "unknown model or phase"
    if not out.timers["step_ms"] or any(raw.get(k) is not None and v is None for k, v in out.timers.items()):
        out.issue = "missing or invalid timers"
        if not out.timers["step_ms"]:
            out.timers.clear()
    out.bound = dict(status="occupancy_only", reason=out.issue) if out.issue else shadow_bound(bundle)
    return out.explain()


def _batch(run, c):
    rows = run.get("concurrency")
    if isinstance(rows, list):
        matches = [r for r in rows if _obj(r).get("concurrency") == c]
        if len(matches) == 1 and _count(matches[0]["concurrency"]) == c:
            return matches[0]
    return {}


def _receipt_timers(out, snap, anatomy, batch):
    if (snap.get("delta_valid", True) is not True or snap.get("is_decode_delta", True) is not True
            or any(k in snap and _count(snap[k]) != 0 for k in _PREFILL)):
        raise ValueError("mixed prefill or invalid phase delta")
    out.windows = _count(snap.get("window_calls", snap.get("windows")))
    if ("window_calls" in snap or "windows" in snap) and not out.windows:
        raise ValueError("missing or idle decode windows")
    if "windows" in snap and _count(snap["windows"]) != out.windows:
        raise ValueError("conflicting window counts")
    if any(k in snap for k in _TIMERS) and snap.get("is_decode_delta") is not True:
        raise ValueError("unverified decode delta")
    timers = _timers(snap, out.windows)
    out.window_rows = _num(snap.get("avg_rows_per_window", anatomy.get("avg_rows_per_window")))
    if "window_rows" in snap and (not _count(snap["window_rows"]) or not out.windows or snap["window_rows"] < out.windows):
        raise ValueError("invalid window rows")
    if out.windows and _count(snap.get("window_rows")):
        measured_rows = snap["window_rows"] / out.windows
        if out.window_rows is not None and abs(out.window_rows - measured_rows) > .0001:
            raise ValueError("window row count mismatch")
        out.window_rows = measured_rows
    step = _num(snap.get("step_ms", snap.get("c1_step_ms") if out.concurrency == 1 else batch.get("step_ms")))
    if "step_ms" in snap and not step:
        raise ValueError("invalid explicit step")
    if step and _num(batch.get("step_ms")) and abs(batch["step_ms"] - step) > .001:
        raise ValueError("conflicting phase steps")
    source = "explicit step"
    if anatomy:
        if not step and _num(anatomy.get("c1_step_ms")):
            step = anatomy["c1_step_ms"]
            source = "C=1 anatomy"
        # These fields are named differently in older worker and coordinator receipts.
        for name, aliases in (("local_ms", ("cuda_local_ms", "c1_coord_local_ms", "coord_local_ms")),
                              ("rpc_ms", ("remote_rpc_ms", "worker_rpc_ms")),
                              ("gpu_ms", ("worker_gpu_ms",)), ("overlap_saved_ms", ("overlap_saved_ms",))):
            if timers[name] is None:
                timers[name] = next((_num(anatomy[k]) for k in aliases if k in anatomy), None)
    if not step and out.windows and batch:
        for key in ("decode_window_s", "wall_s"):
            if _num(batch.get(key)):
                step, source = batch[key] * 1000 / out.windows, key + " / calls"
                break
    if step:
        timers["step_ms"] = step
        out.step_source = source
    elif timers["step_ms"]:
        out.step_source = "stage sum"
    if not timers["step_ms"]:
        raise ValueError("no phase step timers")
    out.timers = timers


def gate5_from_receipt(doc, phase):
    """Use the requested concurrency only. A whole-run snapshot is never a phase."""
    m = _obj(doc.get("metrics"))
    rig = _obj(doc.get("rig"))
    topo = _obj(doc.get("topology"))
    model = _text(_obj(topo.get("model")).get("id"))
    if doc.get("schema") == STANDALONE_BASELINE_SCHEMA:
        model = _text(_obj(doc.get("model")).get("slug"))
    source = _obj(m.get("telemetry"))
    breakdown = _obj(m.get("breakdown"))
    dag = _obj(_obj(m.get("roofline")).get("dag_bound"))
    c = int(phase[1:]) if _text(phase) and re.fullmatch(r"c[1-9][0-9]{0,4}", phase) else None
    snap = _obj(_obj(m.get("concurrency_stats", source.get("concurrency_stats"))).get(phase))
    anatomy = _obj(breakdown.get("step_anatomy")) if c == 1 else {}
    if not snap and c == 1:
        snap = _obj(m.get("afd_stats_c1", source.get("c1_stats")))
    cfg = _obj(m.get("run_config"))
    out = DagOccupancyData(model=model, rig=_text(rig.get("short_name")) or "", concurrency=c,
                           origin=receipt_label(doc),
                           telemetry_version=_count(snap.get("telemetry_version")),
                           schedule_family=_text(snap.get("schedule_family")))
    mem = _obj(m.get("memory"))
    swap = [_num(mem[k]) for k in ("system_swap_used_mb", "swap_mb", "mac_swap_used_mb") if k in mem]
    if None not in swap:
        out.swap_mb = max(swap, default=None)
    out.bound = dict(status="occupancy_only", reason="no matching DAG report")
    if not c or not model or doc.get("schema") not in (BENCHMARK_SCHEMA, STANDALONE_BASELINE_SCHEMA):
        out.issue = "unknown model, phase or receipt schema"
        return out.explain()
    if any(row.get("source") == "projected" for row in (doc, m, snap)):
        out.issue = "projection · no measured step"
        return out.explain()
    if any(not _same_model(model, row[k]) for row in (cfg, snap) for k in ("model", "model_id", "server_model") if k in row):
        out.issue = "model identity mismatch"
        return out.explain()
    if "concurrency" in snap and _count(snap["concurrency"]) != c:
        out.issue = "concurrency mismatch"
        return out.explain()
    batch = _batch(m, c) if c > 1 else {}
    if c > 1 and not batch and isinstance(m.get("concurrency"), list) and any(
            _obj(r).get("concurrency") == c for r in m["concurrency"]):
        out.issue = "duplicate or invalid concurrency point"
        return out.explain()
    if c > 1 and not batch and not snap:
        out.issue = "missing concurrency point"
        return out.explain()
    # Request parity and wall throughput are independent of decode-stage
    # occupancy. A valid paired workload can still have mixed prefill counters.
    if all(snap.get(k) not in ("none", "off") for k in ("active_drafter", "drafter_mode")):
        out.draft.update(matched_draft(doc, c, model=model) or {})
    try:
        _receipt_timers(out, snap, anatomy, batch)
    except ValueError as exc:
        out.issue = str(exc)
        if out.issue != "no phase step timers":
            return out.explain()
    single = _obj(m.get("c1")) if c == 1 else {}
    _usage(out, snap, _obj(single.get("draft_stats")))
    prompts = _obj(single.get("prompts"))
    if not out.cache and prompts and all(_count(_obj(s).get("prompt_tokens")) and
                                         _count(s.get("cached_tokens")) is not None and
                                         s["cached_tokens"] <= s["prompt_tokens"] for s in prompts.values()):
        out.cache = dict(cached=sum(s["cached_tokens"] for s in prompts.values()),
                         total=sum(s["prompt_tokens"] for s in prompts.values()), unit="tokens")
    engine = _obj(doc.get("engine"))
    if dag and out.timers:
        if (not _text(rig.get("id")) or not re.fullmatch("[a-f0-9]{40}(?:[a-f0-9]{24})?", _text(engine.get("commit")) or "")
                or out.step_source == "stage sum" or (cfg.get("commit") and cfg.get("commit") != engine.get("commit"))
                or (dag.get("notation") and _obj(dag["notation"]).get("L_local") != _obj(topo.get("placement")).get("local_layers"))):
            out.bound["reason"] = "missing parent identity or wall clock"
        else:
            out.bound = shadow_bound(dict(phase=phase, model_id=model, receipt_id=doc.get("id"),
                                          window_rows=out.window_rows, timers=out.timers, sidecar=dag,
                                          schedule_family=out.schedule_family, telemetry_version=out.telemetry_version),
                                     embedded=True)
    return out.explain()
