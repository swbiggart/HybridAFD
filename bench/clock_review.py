# SPDX-License-Identifier: Apache-2.0
"""Bind reviewed Metal and worker warnings to the same published observations and explanation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from cli.receipt_evidence import loads

RECORD = "bench/clock_review.json"
REPORT = "docs/METAL_PROBES.md"
RPC_REPORT = "docs/RPC_TIMING.md"
FINDINGS = "docs/BENCHMARK_FINDINGS.md"
SCHEMA = "hybridafd.timing_review.v1"
# Release review binds the published explanation and expanded receipt bytes.
# Until the exact evidence has been reviewed no investigation can clear.
REVIEWED_RECORDS: frozenset[str] = frozenset({
    "7f63d75a35f2d197aeb498b3c74ba36b592b334a710a93a0bca73bd69956fea3",
    "523ffa31a710f5243d8fc90623a1910d09f0077458ef84dd73de151c8a6dcfc6",
    "3f6ea7b5c7afbba8eb07932c8b0a1c37857c0b83acd2384592dc822d5fb6b8cd",
    "1bd344d30422aa0893297c20703abb83a11613112aaf890aacc5b6c5a6f6e761",
    "4d73ea988212307aa640f7ca78e6196259d2b49b4b93e6113953c83d180b8baa",
    "3a874798bc192654b6a5ad31364f6c94f327b0cc9684c0fc62579126e853fa78",
})


def require(value):
    if not value:
        raise ValueError("missing or changed timing review")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(receipt):
    # Use the expanded values to bind lab and compact public copies equally,
    # omitting only the verbose per-layer placement array and prompt text_preview
    # snippets stripped on public export (scripts/publish_public.sh).
    if isinstance(receipt, dict):
        copied = False
        topo = receipt.get("topology")
        placement = topo.get("placement") if isinstance(topo, dict) else None
        if isinstance(placement, dict) and "layers" in placement:
            receipt = dict(receipt)
            copied = True
            topo = dict(topo)
            placement = dict(placement)
            placement.pop("layers", None)
            topo["placement"] = placement
            receipt["topology"] = topo
        metrics = receipt.get("metrics")
        if isinstance(metrics, dict):
            new_metrics = None
            for blk_k in ("c1", "opt_in_drafter"):
                blk = metrics.get(blk_k)
                prompts = blk.get("prompts") if isinstance(blk, dict) else None
                if isinstance(prompts, dict) and any(
                    isinstance(pv, dict) and "text_preview" in pv for pv in prompts.values()
                ):
                    if new_metrics is None:
                        if not copied:
                            receipt = dict(receipt)
                            copied = True
                        new_metrics = dict(metrics)
                    new_blk = dict(blk)
                    new_blk["prompts"] = {
                        pk: ({k: v for k, v in pv.items() if k != "text_preview"} if isinstance(pv, dict) else pv)
                        for pk, pv in prompts.items()
                    }
                    new_metrics[blk_k] = new_blk
            if new_metrics is not None:
                receipt["metrics"] = new_metrics
    return sha(json.dumps(receipt, allow_nan=False, separators=(",", ":"), sort_keys=True).encode())


def read(root, name):
    file = root / name
    require(file.is_file() and file.resolve() == file)
    return file.read_bytes()


def match_clock(receipt, warning):
    floors = receipt["metrics"]["roofline"]["empirical_floors"]
    ratio = floors["dvfs_droop_ratio"]
    blocks = floors["dvfs"]["guarded_block_ratios"]
    require(isinstance(blocks, list) and len(blocks) == 2
            and all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in blocks))
    worst_block = max(blocks)
    expected_msg = (
        f"dvfs_droop_ratio: investigate {ratio:.4f}x after a 20 ms gap (limit 1.35x)"
        if ratio > 1.35
        else f"dvfs_droop_ratio: investigate block droop {worst_block:.4f}x after a 20 ms gap (pooled {ratio:.4f}x, limit 1.35x)"
    )
    require(receipt["fingerprint_schema"] == 2 and receipt["metrics"]["roofline"]["status"] == "warn"
            and math.isfinite(ratio) and (ratio > 1.35 or worst_block > 1.35) and
            warning == expected_msg)
    attempts = floors["clock_attempts"]
    require(len(attempts) == 2)
    for a in attempts:
        require(re.fullmatch(r"[a-f0-9]{64}", a["probe_sha256"])
                and len(a["blocks"]) == len(a["pulses_us"]) == 2
                and all(type(x) in (float, int) and math.isfinite(x) and x > 0
                        for x in (a["pooled"], *a["blocks"], *a["pulses_us"]))
                and (a["pooled"] > 1.35 or max(a["blocks"]) > 1.35))
    first, repeat = attempts
    require(first["probe_sha256"] != repeat["probe_sha256"] == floors["probe_sha256"]
            and repeat["pooled"] == ratio
            and [round(x, 6) for x in repeat["blocks"]] == floors["dvfs"]["guarded_block_ratios"]
            and [round(x, 6) for x in repeat["pulses_us"]] == floors["dvfs"]["pulse_medians_us"])
    return attempts


def rpc_observations(receipt):
    """Recompute the two hard limits from one validated, native C=1 window."""
    from bench.validate_receipts import _check_rpc_budget, native_rpc_intervals

    data = receipt["metrics"]
    timing = native_rpc_intervals(receipt)
    require(timing is not None)
    failures, warnings = [], []
    _check_rpc_budget(data, timing, failures, warnings)
    require(not failures and len(warnings) <= 1)
    bd = data["breakdown"]
    path = data["roofline"]["pathologies"]
    out = {
        "echo_us": data["wire"]["wire_bf16_echo_us"],
        "pairs": data["wire"]["echo_pairs"],
        "rtt_us": bd["avg_wire_rtt_us"], "wall_us": bd["avg_mac_wall_us"], "gpu_us": bd["avg_mac_gpu_us"],
        **{k: path[k] for k in ("transport_residual_us", "transport_limit_us", "endpoint_non_gpu_us",
                                "combined_residual_us", "combined_limit_us")},
        "warning": warnings[0] if warnings else None,
    }
    if "payload_extra_us" in path:
        out["payload_extra_us"] = path["payload_extra_us"]
    if "overlap_queue_us" in path:
        out["overlap_queue_us"] = path["overlap_queue_us"]
        out["raw_combined_residual_us"] = path["raw_combined_residual_us"]
    return out


def rpc_row(name, observation):
    a = observation
    label = "Investigate" if a["warning"] else "Within limits"
    echo = f"{a['echo_us']:.2f}"
    if a.get("payload_extra_us"):
        echo += f" (+{a['payload_extra_us']:.2f})"
    combined = f"{a['combined_residual_us']:.2f} / {a['combined_limit_us']:.2f}"
    if a.get("overlap_queue_us"):
        combined += f" (raw {a['raw_combined_residual_us']:.2f} - {a['overlap_queue_us']:.2f} ov)"
    return (f"| [{Path(name).stem}](../{name}) | {a['pairs']:,} | {echo} | "
            f"{a['rtt_us']:.2f} | {a['wall_us']:.2f} | {a['gpu_us']:.2f} | "
            f"{a['transport_residual_us']:.2f} / {a['transport_limit_us']:.2f} | "
            f"{a['endpoint_non_gpu_us']:.2f} | {combined} | "
            f"{label} |")


def rpc_report(observations):
    lines = [
        "# Hybrid worker timing", "",
        "Each row shows the mean time per remote call at one active request. All times are in microseconds. "
        "The echo is the median of the measured 1-row BF16 round trips (plus `(+Δ)` line-rate serialization for "
        "additional rows per RPC when speculative decoding sends more than one row per call). Each pair of values "
        "shows the observation followed by its hard limit. The checks use the recorded intervals before display rounding.", "",
        "| Receipt | Echo pairs | Echo | Round trip | Worker | GPU | Network / limit | Worker outside GPU | "
        "Total outside GPU / limit | Review |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *(rpc_row(name, a) for name, a in sorted(observations.items())), "",
        "The network estimate subtracts the first worker’s service time from the round trip. The worker timer "
        "starts before it reads the request body, so that interval can include receive delays. It can also "
        "include queue waits and work on the second Mac. The GPU timer covers the encoder after its start gate. "
        "Overlapping lanes contribute individual calls to these means.", "",
        "Network time must stay at or below 2.5 times the payload-adjusted echo (the 1-row BF16 echo plus "
        "`(rows - 1) * (request_bytes + response_bytes) * 8 / (link_gbps * 1000)` µs when verified against topology). "
        "Total time outside the GPU subtracts encoder "
        "time from the full round trip; for single-Mac two-lane ping-pong runs with verified single-queue "
        "execution (`run_config.worker_dual_queue == false`) and worker-reported `avg_queue_wait_us > 0`, it "
        "also deducts provably GPU-busy sibling-queue overlap `max(0, worker + gpu - 2 * (upper_us + lm_head_us))` "
        "(capped by `worker - gpu`, the sibling GPU share, and `avg_queue_wait_us`, annotated as `raw - ov`). "
        "Multi-Mac (`EP>=2`), dual-queue, unverified-queue, and non-ping-pong runs receive zero overlap deduction. "
        "Its limit is 180 µs plus 2.5 times the payload-adjusted echo. "
        "Any worker interval outside the GPU above 180 µs requires a [published investigation](BENCHMARK_FINDINGS.md). "
        "These means describe the whole C=1 window. Individual calls can take longer.", "",
    ]
    return "\n".join(lines).encode()


def published(root: Path, outcome, names):
    """Only exact reviewed findings may clear exit 2. Keep both timing limits unconditional."""
    try:
        root = root.resolve()
        data = read(root, RECORD)
        require(sha(data) in REVIEWED_RECORDS)
        record = loads(data.decode())
        report = read(root, REPORT)
        rpc = read(root, RPC_REPORT)
        findings = read(root, FINDINGS)
        require(record["schema"] == SCHEMA and sha(report) == record["report_sha256"]
                and sha(rpc) == record["rpc_report_sha256"] and sha(findings) == record["findings_sha256"]
                and re.fullmatch("[0-9a-f]{40}", record["engine"]))
        require(outcome["exit_code"] == 2 and outcome["ok"] is True and outcome["failed"] == 0
                and outcome["failures_by_gate"] == {} and outcome["checked"] == len(names)
                and outcome["passed"] == len(names) - outcome["warned"])
        rows = outcome["results"]
        require(len(rows) == len(names) == len(set(names)) and {r["name"] for r in rows} == set(names))
        found, by_gate = [], {}
        for r in rows:
            name = r["name"]
            require(r["ok"] is True and r["hard_fails"] == r["waivers"] == r["failing_gates"] == [])
            if not r["soft_warns"]:
                require(name not in record["receipts"] and r["exit_code"] == 0 and not r["warning_gates"])
                continue
            require(re.fullmatch(r"benchmarks/receipts/[\w.-]+\.json", name) and r["exit_code"] == 2)
            receipt = loads(read(root, name).decode())
            receipt_engines = record.get("receipt_engines")
            expected_engine = (receipt_engines.get(name) if isinstance(receipt_engines, dict) and name in receipt_engines
                               else record["engine"])
            require(isinstance(expected_engine, str) and re.fullmatch("[0-9a-f]{40}", expected_engine)
                    and receipt["engine"]["commit"] == expected_engine
                    and identity(receipt) == record["receipts"][name]
                    and receipt["metrics"]["roofline"]["status"] == "warn")
            expected = {}
            observation = rpc_observations(receipt)
            require(rpc_row(name, observation).encode() in rpc.splitlines())
            if observation["warning"]:
                expected["hop_latency"] = observation["warning"]
            ratio = receipt["metrics"]["roofline"]["empirical_floors"]["dvfs_droop_ratio"]
            blocks = receipt["metrics"]["roofline"]["empirical_floors"]["dvfs"]["guarded_block_ratios"]
            require(type(ratio) in (float, int) and math.isfinite(ratio) and ratio > 0
                    and isinstance(blocks, list) and len(blocks) == 2
                    and all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in blocks))
            worst_block = max(blocks)
            if ratio > 1.35 or worst_block > 1.35:
                expected["dvfs_droop_ratio"] = (
                    f"dvfs_droop_ratio: investigate {ratio:.4f}x after a 20 ms gap (limit 1.35x)"
                    if ratio > 1.35
                    else f"dvfs_droop_ratio: investigate block droop {worst_block:.4f}x after a 20 ms gap (pooled {ratio:.4f}x, limit 1.35x)"
                )
                for a in match_clock(receipt, expected["dvfs_droop_ratio"]):
                    require(f"| {a['blocks'][0]:.3f}× | {a['blocks'][1]:.3f}× | {a['pooled']:.3f}× "
                            f"| {a['pulses_us'][0]:.1f} | {a['pulses_us'][1]:.1f} |".encode() in report)
            require(expected and sorted(expected) == r["warning_gates"]
                    and sorted(expected.values()) == sorted(r["soft_warns"])
                    and f"## [{Path(name).stem}](../{name})".encode() in findings.splitlines())
            for gate in expected:
                by_gate.setdefault(gate, []).append(name)
            found.append(name)
        require(found and len(found) == outcome["warned"]
                and outcome["warnings_by_gate"] == {k: sorted(v) for k, v in by_gate.items()})
        return sorted(found)
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, TypeError, ValueError):
        return []
