# SPDX-License-Identifier: Apache-2.0
"""Launch settings recovered from archived raw captures and the original launcher."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from bench.regression_budget import _c8, _peaks

# The previous throughput refresh kept the four-slot memory record. Use a
# separate, same-release replay for the corresponding eight-slot memory only.
# Never change a measured speed, latency, draft comparison, or published file.
_CONTROLLED = {
    "standalone_m5max_128g_qwen4_fp8": ("m5max", 40960, 2, "nvme"),
    "standalone_m5ultra_512g_qwen4_fp8": ("m5ultra", 163840, 8, "rtx_ram"),
    "standalone_m5ultra_512g_qwen4_bf16": ("m5ultra", 163840, 8, "rtx_ram"),
}


def _controlled_peak(reference: dict, evidence: dict, control: dict) -> dict:
    node, context, cache, ple = _CONTROLLED[reference["id"]]
    engine = reference["engine"]
    settings = (engine["parallel_slots"], engine["context_len"], engine["prompt_cache_gib"],
                engine["ple_offload"])
    before = reference["metrics"]
    mem = before["memory"]
    nodes = mem["nodes"]
    if (settings != (8, context, cache, ple) or evidence["recorded"]["parallel_slots"] != 4
            or len(nodes) != 1 or nodes[0]["node_id"] != node or nodes[0]["kind"] != "metal"
            or control.get("reference_sha256") != evidence["reference_sha256"]
            or control.get("profile") != reference["id"]
            or control.get("launch") != [8, context, cache, ple]
            or control.get("release_commit") != "9d7664701f5a2fc96bf75cb6619accb8863c2f3f"
            or control.get("control_commit") != "dc9ed56dd2eb0ced6675160bf105b9c63029b346"
            or control.get("peak_active_streams") != 8 or type(control.get("swap_mb")) not in (int, float)
            or control["swap_mb"] != 0
            or control.get("metric") != "process_lifetime_phys_footprint"
            or any(not re.fullmatch("[0-9a-f]{64}", control.get(name, ""))
                   for name in ("report_sha256", "benchmark_sha256", "samples_sha256", "server_sha256"))):
        raise ValueError("incompatible reference memory replay")
    c1 = control["continuations"]
    prompts = before["c1"]["prompts"]
    if (len(prompts) != 7 or c1.keys() != prompts.keys()
            or any(not re.fullmatch("[0-9a-f]{64}", digest)
                   or not re.fullmatch("[0-9a-f]{16,64}", prompts[name]["sha256"])
                   or not digest.startswith(prompts[name]["sha256"]) for name, digest in c1.items())):
        raise ValueError("different reference continuations")
    size = control["physical_peak_bytes"]
    if type(size) is not int or not 0 < size <= nodes[0]["cap_gib"] * 2**30:
        raise ValueError("invalid reference physical peak")
    peak = size / 2**30
    # phys_footprint includes resident PLE. The old node estimate added PLE
    # separately. Use the same unrounded process counter for both new values.
    replay = {**mem, "mac_phys_footprint_peak_gb": peak,
              "mac_phys_footprint_peak_bytes": size, "replay_counter": control["metric"],
              "nodes": [{**nodes[0], "peak_gib": peak}]}
    evidence["memory_control"] = {"published": _peaks(before), "matched": control}
    return {**reference, "metrics": {**before, "memory": replay}}


# Release launcher line, number of coordinator processes. Only the two
# Nemotron launches use the admission-only control commit.
_COORDINATORS = {
    "inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma": (1050, 1),
    "nemotron3_super_nvfp4_sim2x5090_m5ultra96": (1017, 2),
    "nemotron3_super_nvfp4_sim5090_m5ultra96": (990, 1),
    "qwen4-35b-bf16-1x6000-m5ultra-25g-tb5-20261208": (965, 1),
    "qwen4-35b-fp8-sim5090-m4pro48-20261209": (934, 1),
    "standalone_rtx6000_96g_qwen4_fp8": (None, 1),
}
_NEMO_CONTROL = "1368b331376a9e5457c323cd9ed415b5c1e9e843"


def _coordinator(reference: dict, digest: str, control: dict) -> tuple[dict, dict]:
    """A matched Linux process observation. Do not change any recorded metric."""
    metrics = reference["metrics"]
    mem = metrics["memory"]
    hybrid = reference["rig"].get("mode") != "standalone_gpu"
    stats = metrics.get("afd_stats") or metrics.get("breakdown", {}).get("afd_stats") or {}
    local = stats.get("local_layers") if hybrid else None
    line, count = _COORDINATORS[reference["id"]]
    sha = _NEMO_CONTROL if line in (1017, 990) else "dc9ed56dd2eb0ced6675160bf105b9c63029b346"
    peaks = control["process_hwm_bytes"]
    launch = control["launch"]
    fields = {"parallel_slots", "context_len", "prompt_cache_gib", "thinking_mode", "ple_offload"}
    if hybrid:
        fields.update(("pingpong_enabled", "pingpong_min_rows"))
        if (control["launcher_sha256"] != "8f8f3c2ef667dd17007dff9116339c4c4bf2395a1989c081e5fc2eb6d24938bd"
                or control["launcher_line"] != line
                or launch["pingpong_enabled"] is not True or launch["pingpong_min_rows"] != 32):
            raise ValueError("incompatible coordinator lane threshold")
        if control["launcher_line"] == 1050:
            fields.add("host_snaps")
            if launch["host_snaps"] is not False:
                raise ValueError("incompatible GPU snapshot policy")
        if control["launcher_line"] == 934:
            expected = dict(cuda_allocator_limit_gib=30.0, worker_prearm=False, worker_spin_wait_us=0, worker_spin_recv_us=0)
            fields.update(expected)
            if any(launch[k] != v for k, v in expected.items()):
                raise ValueError("incompatible portable launch")
    if (reference["engine"]["version"] != "0.3.0" or reference["id"] != control["profile"]
            or (control["serving_rss_bytes"] is not None) != hybrid
            or digest != control["reference_sha256"]
            or control["release_commit"] != "9d7664701f5a2fc96bf75cb6619accb8863c2f3f"
            or control["control_commit"] != sha or hybrid != (line is not None)
            or (not hybrid and (control["launcher_line"] is not None or control["launcher_sha256"] is not None))
            or not re.fullmatch("[a-f0-9]{12}", control["session"])
            or any(not re.fullmatch("[a-f0-9]{64}", control[key + "_sha256"])
                   for key in ("request_set", "report", "benchmark", "samples", "server", "client", "commands"))
            or set(launch) != fields or control["metric"] != "linux_process_vmhwm"
            or type(peaks) is not list or len(peaks) != count or any(type(n) is not int or n <= 0 for n in peaks)
            or control["local_layers"] != local or "host_rss_hwm_gib" in mem
            or (hybrid and (mem["host_rss_gib"] != mem["host_rss_peak_gib"] or type(local) is not int))
            or "host_rss_peak_gib" not in mem or "_coordinator_control" in reference):
        raise ValueError("incompatible coordinator memory replay")
    return ({**reference, "_coordinator_control": control},
            {"reference_sha256": digest, "coordinator_control": control})


def report_launch(report: dict, evidence: dict) -> None:
    """Also disclose the candidate delta to each superseded four-slot figure."""
    report["reference_launch"] = evidence
    if "coordinator_control" in evidence:
        for row in report["comparisons"]:
            if row["run"] != "primary":
                continue
            if row["metric"] == "memory.host_final_rss_gib":
                row["reference_basis"] = "published post-workload sample against post-workload RSS"
            if row["metric"] == "memory.host_rss_hwm_gib" or row["metric"].startswith("memory.host_process_hwm"):
                row["reference_basis"] = "release replay with Linux process lifetime high-water counters"
    if "memory_control" in evidence:
        old = evidence["memory_control"]["published"]
        for row in report["comparisons"]:
            key = row["metric"].removeprefix("memory.")
            if row["run"] == "primary" and key in old:
                row["published_reference"] = old[key]
                row["change_vs_published_percent"] = round((row["candidate"] / old[key] - 1) * 100, 6)
                row["reference_basis"] = "eight-slot release replay"


def _cold(reference: dict, digest: str, control: dict) -> dict:
    plans = {"hy4_flash_fp8_sim5090_m5ultra256": (["8k", "32k"], "0e5140e8aa70"),
             "inkling2_mini_nvfp4_sim5090_m5ultra96": (["8k"], "74be2f861e81")}
    if (reference["engine"]["version"] != "0.3.0" or reference["id"] != control["profile"]
            or digest != control["reference_sha256"] or "_cold_control" in reference
            or plans.get(reference["id"]) != (control["windows"], control["session"])
            or control["protocol_sha256"] != "930fd7fb6ebc12bc1075a344a0f0c1ec2756e2ec9df08263c3ea77d35cff6f96"
            or control["release_commit"] != "9d7664701f5a2fc96bf75cb6619accb8863c2f3f"
            or control["control_commit"] != "dc9ed56dd2eb0ced6675160bf105b9c63029b346"
            or any(not re.fullmatch("[0-9a-f]{64}", obj[k + "_sha256"])
                   for obj, keys in [(control, ("request_set", "server", "client", "outputs")),
                                     *((trial, ("report", "benchmark")) for trial in control["trials"])]
                   for k in keys)):
        raise ValueError("incompatible cold replay evidence")
    return {**reference, "_cold_control": control}


def observed_launch(text: str, reference: dict) -> tuple[dict, dict]:
    """Recover v0.3.0 primary launch parameters only for a byte-identical Git blob.

    The old runner refreshed metrics but retained a template's slot and context
    labels. Keep the blob and all measurements intact. The comparison reports
    the original labels and the evidence used to recover the launch.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    history = json.loads(Path(__file__).with_name("launch_history.json").read_bytes())
    row = history["observations"].get(digest)
    controls = history.get("coordinator_controls", {})
    cold = history.get("cold_controls", {}).get(digest)
    if cold is not None:
        reference = _cold(reference, digest, cold)
        if digest in controls:
            raise ValueError("overlapping control groups")
        if not row:
            return reference, {"reference_sha256": digest, "cold_control": cold}
    if not row and digest in controls:
        return _coordinator(reference, digest, controls[digest])
    if not row:
        return reference, {}
    if (reference["id"] != row["profile"] or reference["engine"]["version"] != history["reference"]
            or _c8(reference["metrics"])["peak_active_streams"] != 8):
        raise ValueError("invalid historical launch evidence")
    field = "config" if "config" in row else "engine"
    keys = {"max_slots"} if field == "config" else {"parallel_slots", "prompt_cache_gib", "context_len"}
    recovered = row[field]
    if not recovered or not recovered.keys() <= keys or not all(type(v) is int and v > 0 for v in recovered.values()):
        raise ValueError("unsupported launch field")
    original = reference[field]
    evidence = {"reference_sha256": digest, "capture_sha256": row["capture_sha256"], "field": field,
                "recorded": {key: original.get(key) for key in recovered}, "observed": recovered}
    if field == "engine":
        evidence.update(launcher_sha256=history["launcher_sha256"], launcher_line=row["launcher_line"])
    else:
        evidence["basis"] = "minimum slot count for eight observed overlapping streams"
    corrected = {**reference, field: {**original, **recovered}}
    if reference["id"] in _CONTROLLED:
        corrected = _controlled_peak(corrected, evidence, row["memory_control"])
    elif "memory_control" in row:
        raise ValueError("unsupported reference memory replay")
    if digest in controls:
        corrected, coordinator = _coordinator(corrected, digest, controls[digest])
        evidence.update(coordinator)
    if cold is not None:
        evidence["cold_control"] = cold
    return corrected, evidence
