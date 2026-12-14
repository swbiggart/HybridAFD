# SPDX-License-Identifier: Apache-2.0
"""Compare matching profiles against a pinned Git tree."""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any


def certified_stream_counts(run: dict) -> dict[int, tuple[int, int]]:
    """Check token totals against completed streams."""
    def count(s: dict) -> int:
        if (s["verified_stream"] is not True or s["stream_precision"] != "exact"
                or s["finish_reason"] not in ("length", "stop")
                or any(type(s[k]) is not int or s[k] <= 0 for k in ("prompt_tokens", "completion_tokens"))
                or any(not re.fullmatch(r"[0-9a-f]{64}", s[k])
                       for k in ("sha256", "framed_sha256", "request_sha256"))):
            raise ValueError("incomplete stream")
        return s["completion_tokens"]

    prompts = run["c1"]["prompts"]
    if not prompts:
        raise ValueError("missing C=1 streams")
    singles = [count(s) for s in prompts.values()]
    totals = {1: (sum(singles), sum(max(1, n - 1) for n in singles))}
    for row in run["concurrency"]:
        c = row["concurrency"]
        ns = [count(s) for s in row["stream_evidence"]]
        if type(c) is not int or c < 2 or c in totals or len(ns) != c:
            raise ValueError("wrong concurrency stream count")
        # The runner gives each concurrent request a distinct seed.
        if len({s["request_sha256"] for s in row["stream_evidence"]}) != c:
            raise ValueError("duplicate concurrency stream")
        totals[c] = (sum(ns), sum(max(1, n - 1) for n in ns))
        if totals[c] != (row["total_out_tokens"], row["total_decode_tokens"]):
            raise ValueError("concurrency stream totals disagree")
    for window in run["context"].values():
        pair = window["stream_evidence"]
        if set(pair) != {"cold", "warm"} or count(pair["cold"]) != count(pair["warm"]):
            raise ValueError("incomplete cold and warm streams")
        for phase, s in pair.items():
            if (s["request_sha256"] != window["request_sha256"] or s["sha256"] != window[phase + "_sha256"]
                    or s["prompt_tokens"] != window["prompt_tokens"]
                    or type(s["cached_tokens"]) is not int or type(window[phase + "_cached_tokens"]) is not int
                    or s["cached_tokens"] != window[phase + "_cached_tokens"]
                    or (s["cached_tokens"] != 0 if phase == "cold"
                        else not 0 < s["cached_tokens"] <= s["prompt_tokens"])
                    or any(s[key] != pair["cold"][key] for key in ("framed_sha256", "sha256", "finish_reason"))):
                raise ValueError("context stream mismatch")
    return totals


def native_window_activity(row: dict, before: dict | None = None) -> bool:
    """Verify that native counters advanced."""
    schedule = row.get("schedule_family")
    if schedule == "standalone":
        keys = ("generation_tokens_total", "decode_rounds_total")
    elif schedule == "staggered_2mb_cabi":
        keys = ("window_calls", "window_rows")
    elif schedule in ("two_lane_intra_layer", "serial"):
        if row.get("family") == "qwen4_moe" or ("calls" in row and "rpc_calls" not in row):
            keys = ("calls", "rows")
        else:
            keys = ("rpc_calls", "rpc_rows", "decode_rpc_calls")
    else:
        return False
    if schedule != "standalone" and "generation_tokens_total" in row:
        keys += ("generation_tokens_total", "decode_rounds_total")
    return all(type(row.get(k)) is int and row[k] > 0
               and (before is None or (type(before.get(k)) is int and before[k] >= 0))
               for k in keys)


def resolve_base(root: Path, ref: str) -> str:
    if not ref or ref.startswith("-"):
        raise ValueError("expected a Git revision")
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=root, stderr=subprocess.PIPE, text=True,
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", sha):
        raise ValueError("invalid Git commit")
    return sha


def reference_text(root: Path, sha: str, relative: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", sha):
        raise ValueError("invalid Git commit")
    if not re.fullmatch(r"benchmarks/(?:receipts|baselines)/[A-Za-z0-9_.-]+\.json", relative):
        raise ValueError(f"expected a canonical receipt path, got {relative!r}")
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{sha}:{relative}"], cwd=root, stderr=subprocess.PIPE, text=True,
    )


def _number(x: Any, name: str, *, positive: bool = True) -> Decimal:
    if type(x) not in (int, float) or not math.isfinite(x) or (positive and x <= 0):
        raise ValueError(f"invalid measurement {name}")
    return Decimal(str(x))


def _check_safety(run: dict, label: str) -> list[str]:
    errors = []
    parity = run["parity"]
    if parity.get("status") != "exact" or parity.get("exact_vs_undrafted") is not True:
        errors.append(f"{label} required exact parity missing")
    for key in set(parity) | {"matched"}:
        if key == "matched" or "exact" in key or key.endswith("_matched"):
            value = parity.get(key)
            if value is True and key != "matched":
                continue
            match = re.fullmatch(r"([1-9]\d*)/\1", str(value))
            if not match:
                errors.append(f"{label} parity failure at {key}")
    for window, row in run["context"].items():
        if row.get("cold_warm_exact", True) is not True:
            errors.append(f"{label} {window} cold and warm parity failed")
    mem = run["memory"]
    for name in set(mem) | {"swap_delta_mb"}:
        if name.endswith(("swap_delta_mb", "swap_growth_mb")) or name in ("swap_mb", "rank0_swap_mb"):
            if _number(mem.get(name), name, positive=False) != 0:
                errors.append(f"{label} {name} must be 0.00 MB")
        if name in ("reserve_overflows", "max_mid_pass_growth_bytes") and _number(
                mem[name], name, positive=False) != 0:
            errors.append(f"{label} {name} must be zero")
    if "swap_before_mb" in mem or "swap_after_mb" in mem:
        if _number(mem["swap_after_mb"], "after", positive=False) > _number(
                mem["swap_before_mb"], "before", positive=False):
            errors.append(f"{label} swap grew despite reported delta")
    return errors


def paired_probe_errors(points: list[dict]) -> list[str]:
    """Check the paired probe schedule and results."""
    errors = []
    seen = set()
    if not isinstance(points, list) or not points:
        return ["no empirical batch points"]
    for i, point in enumerate(points):
        try:
            if not isinstance(point, dict) or point.get("timing_method") != "paired_metal_math_v1":
                raise ValueError("requires paired_metal_math_v1 measurements")
            size = point["batch"]
            if type(size) is not int or size <= 0 or size in seen:
                raise ValueError("invalid or duplicate batch")
            seen.add(size)
            if type(point["pairs"]) is not int or point["pairs"] < 2 or point["pairs"] % 2:
                raise ValueError("requires balanced, even pairs of measurements")
            if (_number(point["exact_bf16_pct"], "exact_bf16_pct") != 100 or
                    _number(point["max_ulp"], "max_ulp", positive=False) != 0):
                raise ValueError("exact pipeline failed 0-ULP parity")
            _number(point["t_mem_copy_us"], "t_mem_copy_us")
            for key, prefix in (("t_exact_us", ""), ("t_relaxed_us", "relaxed_")):
                elapsed = _number(point[key], key)
                parts = sum(_number(point[prefix+k], prefix+k) for k in ("gu_us", "dc_us"))
                # The probe writes individual medians and totals to 4 decimal places.
                if abs(parts - elapsed) > Decimal("0.00015"):
                    raise ValueError(f"{key} disagrees with measured component times")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            errors.append(f"batch_points[{i}] invalid paired proof: {exc}")
    return errors


def parity_proof(metrics: dict) -> list[str]:
    """Require complete, paired digests on new measurements only. No cross-quant comparison."""
    problems = []

    def check(left, right, name):
        if not isinstance(left, str) or not re.fullmatch(r"[0-9a-f]{64}", left) or left != right:
            problems.append(f"{name} needs matching full SHA-256 digests")

    try:
        primary = metrics["c1"]["prompts"]
        if not primary:
            raise ValueError("missing C=1 prompts")
        for label, run in (("primary", metrics), ("opt_in_drafter", metrics.get("opt_in_drafter"))):
            if run is None and label not in metrics:
                continue
            prompts = run["c1"]["prompts"]
            if set(prompts) != set(primary) or run["parity"]["matched"] != f"{len(primary)}/{len(primary)}":
                raise ValueError(f"{label} parity roster differs from C=1 prompts")
            for name, row in prompts.items():
                expected = primary[name]["undrafted_sha256"]
                check(row["sha256"], expected, f"{label}.{name}")
                if "undrafted_sha256" in row:
                    check(row["sha256"], row["undrafted_sha256"], f"{label}.{name}.undrafted")
                if row.get("exact", True) is not True or row.get("ok", True) is not True:
                    problems.append(f"{label}.{name} failed")
            if not run["context"]:
                raise ValueError(f"{label} missing context evidence")
            # Optional drafting can have a smaller limit but must cover common windows.
            required = set(metrics["context"]) & {"8k", "32k"}
            if not required <= set(run["context"]) <= set(metrics["context"]):
                raise ValueError(f"{label} missing shared or unmatched context window")
            for window, row in run["context"].items():
                original = metrics["context"][window]
                check(row["request_sha256"], original["request_sha256"], f"{label}.{window}.request")
                if row["prompt_tokens"] != original["prompt_tokens"]:
                    problems.append(f"{label}.{window} token count differs from primary")
                check(row["cold_sha256"], original["cold_sha256"], f"{label}.{window}.primary")
                check(row["cold_sha256"], row["warm_sha256"], f"{label}.{window}")
                if row["cold_warm_exact"] is not True:
                    problems.append(f"{label}.{window} cold/warm mismatch")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        problems.append(f"missing or invalid parity evidence: {exc}")
    return problems


def _concurrent_workload(run: dict) -> dict:
    """Pin the measured work at every concurrency, including C=16 if present."""
    shape = {}
    keys = ("min_completion_tokens", "max_completion_tokens", "total_out_tokens", "total_decode_tokens")
    for row in run["concurrency"]:
        c = row["concurrency"]
        counts = tuple(row[k] for k in keys)
        if (type(c) is not int or c < 2 or c in shape or row["succeeded"] != c
                or row["agg_method"] != "wall" or any(type(n) is not int or n <= 0 for n in counts)):
            raise ValueError("invalid concurrency workload")
        least, most, generated, decoded = counts
        if not least * c <= generated <= most * c or decoded != generated - c:
            raise ValueError("inconsistent concurrent token totals")
        if "stream_evidence" in row:
            lengths = [r["completion_tokens"] for r in row["stream_evidence"]]
            if (len(lengths) != c or any(type(n) is not int for n in lengths)
                    or (min(lengths), max(lengths), sum(lengths)) != counts[:3]):
                raise ValueError("concurrent lengths disagree with stream evidence")
        shape[c] = counts
    return shape


def _c8(run: dict) -> dict:
    matches = [r for r in run["concurrency"] if r["concurrency"] == 8]
    if len(matches) != 1 or matches[0]["succeeded"] != 8 or matches[0]["agg_method"] != "wall":
        raise ValueError("expected one complete C=8 wall-time result")
    return matches[0]


def _check_replay_peak(run: dict) -> None:
    """The eight-slot reference and measured peak must use the same process counter."""
    memory = run["memory"]
    nodes = memory["nodes"]
    size = memory.get("mac_phys_footprint_peak_bytes")
    if (type(size) is not int or size <= 0 or len(nodes) != 1 or nodes[0]["kind"] != "metal"
            or nodes[0].get("peak_source") != "process lifetime physical footprint"
            or _c8(run).get("peak_active_streams") != 8):
        raise ValueError("expected an eight-stream process lifetime physical footprint")
    gib = size / 2**30
    if (memory.get("mac_phys_footprint_peak_gb") != gib or nodes[0].get("phys_peak_gib") != gib
            or nodes[0].get("peak_gib") != gib or gib > nodes[0]["cap_gib"]):
        raise ValueError("inconsistent physical peak bytes, GiB or cap")


def check_paired_streams(metrics: dict, sha: str) -> None:
    """Check each served request against an independent same-engine control."""
    def signature(s):
        return tuple(s[k] for k in ("request_sha256", "prompt_tokens", "completion_tokens",
                                    "sha256", "framed_sha256", "finish_reason"))

    def streams(run):
        certified_stream_counts(run)
        return ({k: signature(s) for k, s in run["c1"]["prompts"].items()},
                {row["concurrency"]: sorted(map(signature, row["stream_evidence"])) for row in run["concurrency"]},
                {k: signature(row["stream_evidence"]["cold"]) for k, row in run["context"].items()})

    controls = metrics["controls"]
    expected = set()
    seen = set()
    first, batches, windows = streams(metrics)
    if not {2, 4, 8} <= set(batches) or not windows:
        raise ValueError("missing batch or context roster")

    def verify(run, label, selection):
        cfg = run["run_config"]
        if (cfg["commit"] != sha or cfg["drafter_selection"] != selection
                or type(cfg["drafts_disabled"]) is not bool or (selection == "dflash2" and cfg["drafts_disabled"])
                or any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("context_len", "parallel_slots"))
                or cfg["thinking_mode"] not in ("on", "off")):
            raise ValueError(f"{label} used a different engine or draft mode")
        raw = run["evidence"]["raw_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", raw) or raw in seen:
            raise ValueError(f"{label} needs a distinct raw capture")
        seen.add(raw)
        prompts, levels, contexts = streams(run)
        if prompts != first or levels.keys() != batches.keys():
            raise ValueError(f"{label} C=1 or concurrency roster mismatch")
        for c, rows in levels.items():
            if rows != batches[c]:
                raise ValueError(f"{label} C={c} request or reply differs")
        if not contexts or any(windows.get(k) != v for k, v in contexts.items()):
            raise ValueError(f"{label} context request or reply differs")

    layout = ("context_len", "parallel_slots", "prompt_cache_gib", "thinking_mode", "ple_offload", "engram_offload")
    choices = [("", metrics, "primary")]
    if "opt_in_drafter" in metrics:
        choices.append(("optional-", metrics["opt_in_drafter"], "dflash2"))
    for prefix, target, selection in choices:
        cfg = target["run_config"]
        verify(target, selection, selection)
        control = target["undrafted_control"]
        if control not in ("reference", prefix + "reference"):
            raise ValueError("wrong undrafted control")
        required = [(control, "none", None)]
        disk = [key for key in ("ple_offload", "engram_offload") if cfg.get(key) in ("nvme", "l14_nvme")]
        if disk:
            required.append((prefix + "resident", selection, disk[0]))
        for key, mode, changed in required:
            run = controls[key]
            other = run["run_config"]
            if (other["drafts_disabled"] is not (mode == "none")
                    or any(other.get(k) != ("rtx_ram" if k == changed else cfg.get(k)) for k in layout)
                    or not set(target["context"]) <= set(run["context"])):
                raise ValueError(f"{key} control does not match the launch")
            if key not in expected:
                verify(run, key, mode)
                expected.add(key)
    if set(controls) != expected:
        raise ValueError("unexpected parity controls")


def request_set_sha256(run: dict) -> str:
    """Bind the primary workload independent of completion order or measured text."""
    certified_stream_counts(run)
    def key(stream):
        return stream["request_sha256"], stream["prompt_tokens"]

    prompts = run["c1"]["prompts"]
    levels = run["concurrency"]
    windows = run["context"]
    if (len(prompts) != 7 or [r["concurrency"] for r in levels] != [2, 4, 8]
            or set(windows) != {"8k", "32k"}):
        raise ValueError("unexpected coordinator replay coverage")
    evidence = {
        "c1": {name: key(stream) for name, stream in prompts.items()},
        "concurrency": [[row["concurrency"], sorted(map(key, row["stream_evidence"]))] for row in levels],
        "context": {name: key(row["stream_evidence"]["cold"]) for name, row in windows.items()},
    }
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def replay_outputs_sha256(run: dict) -> str:
    """Bind completions to the requests that produced them, independent of arrival order."""
    def key(s):
        return [s[k] for k in ("request_sha256", "sha256", "framed_sha256", "completion_tokens", "finish_reason")]

    result = {"singles": sorted(map(key, run["c1"]["prompts"].values())),
              "levels": [sorted(map(key, level["stream_evidence"])) for level in run["concurrency"]],
              "windows": {k: [key(row["stream_evidence"][phase]) for phase in ("cold", "warm")]
                          for k, row in run["context"].items()}}
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _check_workload(control: dict, sample: dict) -> None:
    """The only matched control is one with the same requests and launch."""
    cfg = sample["run_config"]
    if (cfg.get("drafts_disabled") is not False or cfg.get("drafter_selection") != "primary"
            or any(cfg.get(k) != v for k, v in control["launch"].items())
            or (control["local_layers"] is not None
                and sample["afd_stats"].get("local_layers") != control["local_layers"])
            or request_set_sha256(sample) != control["request_set_sha256"]):
        raise ValueError("different coordinator launch or replay workload")
    if "trials" in control and replay_outputs_sha256(sample) != control["outputs_sha256"]:
        raise ValueError("different continuation from matched timing runs")


def _coordinator_peaks(control: dict, sample: dict, before: dict, after: dict) -> None:
    """Apply the same 3% limit independently to lifetime and serving observations."""
    _check_workload(control, sample)
    mem = sample["memory"]
    reference, measured = control["process_hwm_bytes"], mem["host_process_hwm_bytes"]
    if (not isinstance(measured, list) or len(measured) != len(reference)
            or any(type(n) is not int or n <= 0 for n in measured)
            or sum(measured) / 2**30 != mem["host_rss_hwm_gib"]
            or not 0 < mem["host_rss_peak_gib"] <= mem["host_rss_hwm_gib"]
            or any(mem.get("host_process_hwm_gib", [])[i] != n / 2**30
                   for i, n in enumerate(measured) if len(measured) > 1)):
        raise ValueError("inconsistent process lifetime high-water marks")
    before["host_rss_hwm_gib"] = sum(reference) / 2**30
    if len(reference) > 1:
        for i, n in enumerate(reference):
            metric = f"host_process_hwm_bytes.{i}"
            before[metric], after[metric] = n, measured[i]

    if control["local_layers"] is not None:
        # The v0.3.0 launcher sampled full_st after the last prompt and
        # used its RSS as the peak when the server returned no host HWM.
        # Keep that end-to-end budget and separately gate the high points.
        rss = [r["host_rss_bytes"] for r in [sample["afd_stats"],
               *(sample["concurrency_stats"][key] for key in ("c1", "c2", "c4", "c8"))]]
        if any(type(n) is not int or not 0 < n <= measured[-1] for n in rss):
            raise ValueError("invalid serving RSS")
        snapshots = control["serving_rss_bytes"]
        if (set(snapshots) != {"c1", "c2", "c4", "c8", "end"}
                or any(type(n) is not int or not 0 < n <= reference[-1] for n in snapshots.values())):
            raise ValueError("invalid serving control")
        before["host_final_rss_gib"] = before.pop("host_rss_peak_gib")
        after["host_final_rss_gib"] = rss[0] / 2**30
        before["host_c1_rss_gib"] = snapshots["c1"] / 2**30
        after["host_c1_rss_gib"] = rss[1] / 2**30
        before["host_serving_rss_gib"] = max(snapshots.values()) / 2**30
        after["host_serving_rss_gib"] = max(rss) / 2**30


def _cold_replay(row: dict, control: dict, window: str) -> None:
    """Keep the published delta. A reproduced miss also gets the fastest same-release control."""
    trials = control["trials"]
    if ([t["phase"] for t in trials] != ["ordered-b", "fresh-c", "fresh-d"]
            or len({t["report_sha256"] for t in trials}) != 3
            or len({t["benchmark_sha256"] for t in trials}) != 3):
        raise ValueError("incomplete cold replay")
    timings = [t["cold_ttft_s"][window] for t in trials]
    fastest = min(_number(t, window) for t in timings)
    published = _number(row["reference"], window)
    candidate = _number(row["candidate"], window)
    reproduced = fastest * 100 > published * 105
    regression = (candidate - fastest) * 100
    matched_miss = regression > fastest * 5
    row.update(published_over_budget=row["investigate"], release_replays_s=timings,
               all_replays_over_budget=reproduced, matched_reference_s=float(fastest),
               matched_regression_percent=round(float(regression / fastest), 6),
               matched_over_budget=matched_miss)
    # Controls explain drift. Only the original receipt sets the release threshold.
    row["reference_basis"] = "published v0.3.0 cold TTFT"


def _peaks(run: dict) -> dict[str, Any]:
    mem = run["memory"]
    peaks = {k: mem[k] for k in ("mac_wired_peak_gib", "gpu_vram_peak_gib", "host_rss_peak_gib",
                                 "host_rss_hwm_gib", "mac_phys_footprint_peak_gb", "vram_peak_gib", "undrafted_vram_peak_gib")
             if k in mem}
    for node in mem.get("nodes", []):
        key = f"{node['kind']}.{node['node_id']}.peak_gib"
        if key in peaks:
            raise ValueError(f"duplicate memory node {key}")
        peaks[key] = node["peak_gib"]
        for i, peak in enumerate(node.get("per_gpu_peak_gib", [])):
            peaks[f"{key}.gpu{i}"] = peak
    for i, peak in enumerate(mem.get("gpu_vram_per_gpu_gib", [])):
        peaks[f"gpu_vram_per_gpu_gib.gpu{i}"] = peak
    if "peak_vram_gib" in run:
        peaks["peak_vram_gib"] = run["peak_vram_gib"]
    return peaks


def _compatibility(reference: dict, current: dict) -> None:
    for key in ("schema", "quant_family", "thinking_mode"):
        if current.get(key) != reference.get(key):
            raise ValueError(f"changed {key}")
    for field, names in (
        ("model", ("slug", "hf_repo", "hf_revision")),
        ("rig", ("id", "mode", "simulated", "node_count")),
        ("config", ("max_slots", "max_context", "local_layers", "tp_size", "ep_world", "split_policy",
                    "wire_format", "engram_offload", "drafter_name", "drafter_enabled", "kv_cache",
                    "model_slug", "context_length", "context_tokens", "local_layer_mask", "parallel_slots",
                    "rank0_start_layer", "rank1_local_layers", "remote_layers", "ple_offload", "start_layer",
                    "slots", "prompt_cache_gib", "gpu0_local_layer_mask", "gpu1_peer_layer_mask", "ep_transport")),
        ("engine", ("runner", "parallel_slots", "context_len", "ple_offload", "prompt_cache_gib", "precision")),
    ):
        old, new = reference.get(field, {}), current.get(field, {})
        for key in names:
            if key not in old:
                continue
            before, after = old[key], new.get(key)
            # Release prose can contain historical peaks. Never require a new
            # measurement to reproduce that prose or relabel its binary v0.3.0.
            if field == "rig" and key == "simulated" and isinstance(before, dict) and isinstance(after, dict):
                before = {k: v for k, v in before.items() if k != "notes"}
                after = {k: v for k, v in after.items() if k != "notes"}
            if field == "engine" and key == "runner" and before == "hybridafd serve --standalone (v0.3.0)":
                if after == "hybridafd serve --standalone":
                    continue
            if before != after:
                raise ValueError(f"changed {field}.{key}")
    if reference.get("topology", {}).get("model", {}).get("id") != current.get("topology", {}).get(
            "model", {}).get("id"):
        raise ValueError("changed hybrid checkpoint")

    def hardware(r):
        keys = ("id", "role", "kind", "chip", "chip_slug", "device", "gpu_sku", "gpus",
                "cap_gib", "mem_limit_gib", "power_limit_w", "clock_limit_mhz")
        return [sorted(tuple(n.get(k) for k in keys) for n in r.get(field, {}).get("nodes", []))
                for field in ("rig", "topology")]

    if hardware(reference) != hardware(current):
        raise ValueError("changed hardware or memory cap")


def compare(reference: dict, current: dict) -> dict:
    """Return unrounded decisions. Investigations and missing coverage stay visible."""
    rows: list[dict] = []
    errors: list[str] = []
    missing: list[str] = []

    def measure(label: str, metric: str, before: Any, after: Any, budget: int, *, rate: bool = False) -> None:
        old, new = _number(before, metric), _number(after, metric)
        loss = (old - new if rate else new - old) * 100
        rows.append({"run": label, "metric": metric, "reference": before, "candidate": after,
                     "regression_percent": round(float(loss / old), 6), "limit_percent": budget,
                     "investigate": loss > budget * old})

    try:
        _compatibility(reference, current)
        old, new = reference["metrics"], current["metrics"]
        if current.get("fingerprint_schema") == 2:
            errors.extend(parity_proof(new))
            if "_cold_control" in reference:
                _check_workload(reference["_cold_control"], new)
            # Compare the actual launch as well as the published profile labels.
            cfg = new.get("run_config", {})
            if old["memory"].get("replay_counter") == "process_lifetime_phys_footprint":
                _check_replay_peak(new)
            for section, names in (("engine", ("parallel_slots", "context_len", "prompt_cache_gib", "ple_offload")),
                                   ("config", ("max_slots", "max_context", "context_length", "ple_offload",
                                               "context_tokens", "parallel_slots", "slots"))):
                for key in names:
                    expected = reference.get(section, {}).get(key)
                    if expected is None:
                        continue
                    observed = ("parallel_slots" if key in ("slots", "max_slots") else
                                "context_len" if key in ("max_context", "context_length", "context_tokens") else key)
                    if cfg.get(observed) != expected:
                        raise ValueError(f"changed primary launch {section}.{key}")
        if ("opt_in_drafter" in old) != ("opt_in_drafter" in new):
            raise ValueError("changed opt-in drafter coverage")
        runs = [("primary", old, new)]
        if "opt_in_drafter" in old:
            extra, current_extra = old["opt_in_drafter"], new["opt_in_drafter"]
            for key in ("id", "hf_repo", "hf_revision", "policy", "block_size", "max_drafts"):
                if key in extra and extra[key] != current_extra.get(key):
                    raise ValueError(f"changed optional drafter {key}")
            for key in ("parallel_slots", "context_len", "ple_offload", "prompt_cache_gib"):
                if key in extra.get("run_config", {}) and extra["run_config"][key] != current_extra.get("run_config", {}).get(key):
                    raise ValueError(f"changed optional launch {key}")
            runs.append(("opt_in_drafter", extra, current_extra))
        for label, base, sample in runs:
            errors.extend(_check_safety(sample, label))
            for key in base["parity"]:
                if ("exact" in key or key.endswith("_matched")) and key not in sample["parity"]:
                    raise ValueError(f"{label} missing parity evidence for {key}")
            if set(sample["c1"]["prompts"]) != set(base["c1"]["prompts"]):
                raise ValueError(f"{label} changed C=1 workload")
            for prompt_id, prompt in base["c1"]["prompts"].items():
                if "prompt_tokens" in prompt and sample["c1"]["prompts"][prompt_id].get("prompt_tokens") != prompt["prompt_tokens"]:
                    raise ValueError(f"{label} changed C=1 prompt size for {prompt_id}")
            measure(label, "c1.pooled_tok_s", base["c1"]["pooled_tok_s"], sample["c1"]["pooled_tok_s"], 3, rate=True)
            if current.get("fingerprint_schema") == 2 and _concurrent_workload(base) != _concurrent_workload(sample):
                raise ValueError(f"{label} changed concurrent workload")
            old8, new8 = _c8(base), _c8(sample)
            measure(label, "c8.agg_tok_s", old8["agg_tok_s"], new8["agg_tok_s"], 5, rate=True)
            if not base["context"]:
                raise ValueError(f"{label} missing reference TTFT windows")
            for name, prev in sorted(base["context"].items()):
                now = sample["context"][name]
                if "cold_warm_exact" in prev and "cold_warm_exact" not in now:
                    raise ValueError(f"{label} missing cold/warm evidence at {name}")
                # Old runners introduced a fresh 12-hex-character prefix on each
                # launch. Its BPE length varies even with an identical document.
                # Accept only this bounded difference, never rescale the timings.
                before_tokens, after_tokens = prev["prompt_tokens"], now["prompt_tokens"]
                if type(before_tokens) is not int or type(after_tokens) is not int or min(before_tokens, after_tokens) <= 0:
                    raise ValueError(f"{label} invalid prompt size at {name}")
                if "target_tokens" in prev and prev["target_tokens"] != now.get("target_tokens"):
                    raise ValueError(f"{label} changed target size at {name}")
                token_budget = 12 if "request_sha256" not in prev and "target_tokens" in now else 0
                if abs(before_tokens - after_tokens) > token_budget:
                    raise ValueError(f"{label} changed prompt size at {name}")
                for metric in ("cold_ttft_s", "warm_ttft_s"):
                    measure(label, f"context.{name}.{metric}", prev[metric], now[metric], 5)
                    rows[-1].update(reference_tokens=before_tokens, candidate_tokens=after_tokens)
                    if (label == "primary" and metric == "cold_ttft_s" and current.get("fingerprint_schema") == 2
                            and name in reference.get("_cold_control", {}).get("windows", ())):
                        _cold_replay(rows[-1], reference["_cold_control"], name)
            before, after = _peaks(base), _peaks(sample)
            if label == "primary" and "_coordinator_control" in reference and current.get("fingerprint_schema") == 2:
                _coordinator_peaks(reference["_coordinator_control"], sample, before, after)
            if not before:
                mem = sample["memory"]
                if (label == "opt_in_drafter" and base.get("id") == "dflash2"
                        and reference["rig"].get("mode") == "standalone_mac"
                        and "rss_gib" in base["memory"] and "rss_peak_bytes" in mem):
                    # v0.3.0 published a two-decimal RSS sample, a lower bound
                    # on its own peak. Allow one full unit of rounding down.
                    # A new lifetime peak below the resulting budget proves
                    # compliance. An excess still needs investigation.
                    floor = int((_number(base["memory"]["rss_gib"], "rss_gib") - Decimal("0.01")) * 2**30)
                    peak = mem["rss_peak_bytes"]
                    if (mem.get("rss_peak_source") != "darwin_child_maxrss_and_resident_samples"
                            or type(peak) is not int or peak / 2**30 < float(_number(mem["rss_gib"], "rss_gib"))):
                        raise ValueError("invalid Mac RSS high-water evidence")
                    measure(label, "memory.rss_peak_bytes", floor, peak, 3)
                    rows[-1].update(regression_upper_bound=True, reference_sample_gib=base["memory"]["rss_gib"])
                else:
                    missing.append(f"{label} peak memory unavailable in reference")
                    if "rss_gib" in base["memory"]:
                        measure(label, "memory.rss_gib", base["memory"]["rss_gib"], mem["rss_gib"], 3)
            for metric, peak in sorted(before.items()):
                measure(label, f"memory.{metric}", peak, after[metric], 3)
                if (label == "primary" and metric in ("host_c1_rss_gib", "host_serving_rss_gib")
                        and reference.get("_coordinator_control", {}).get("serving_rss_bytes") is not None):
                    published = _number(base["memory"]["host_rss_peak_gib"], metric)
                    delta = (_number(after[metric], metric) - published) * 100
                    rows[-1].update(published_sample_gib=float(published), published_sample_phase="after_workload",
                                    published_delta_percent=round(float(delta / published), 6),
                                    published_over_budget=delta > 3 * published,
                                    reference_basis="v0.3.0 replay at matching serving phase")
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        errors.append(f"missing, invalid or incomparable data: {exc}")
    investigations = [r for r in rows if r["investigate"]]
    return {"status": "fail" if errors else "investigate" if investigations else "partial" if missing else "pass",
            "hard_failures": errors, "unavailable": missing, "investigations": investigations, "comparisons": rows}
