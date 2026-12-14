# SPDX-License-Identifier: Apache-2.0
"""Strict offline inputs and metric joins. A placement preset is never a measurement key."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
from functools import lru_cache
from pathlib import Path

from cli.catalog import Catalog, REPO_ROOT, parse_layer_mask_spec
from cli.errors import HybridAFDError
from cli.receipt_evidence import unpack
from cli.schemas import BENCHMARK_SCHEMA


def _finite(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _decode(raw, *, labels_only=False):
    def unique(items):
        result = dict(items)
        if len(items) != len(result):
            raise ValueError("duplicate field")
        return result

    def number(s):
        value = float(s)
        if not math.isfinite(value):
            raise ValueError("nonfinite number")
        return value

    def integer(s):
        if len(s) > 20:
            raise ValueError("oversized integer")
        return int(s)

    d = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_float=number,
                   parse_constant=number, parse_int=integer)
    if not isinstance(d, dict):
        raise ValueError("expected a JSON object")
    # Reject unsafe text before a registry key, lock identifier or validation error can reach a terminal.
    def validate(item, level):
        if level > 40:
            raise ValueError("excessive nesting")
        if isinstance(item, dict):
            for k, v in item.items():
                validate(k, level + 1)
                validate(v, level + 1)
        elif isinstance(item, list):
            for v in item:
                validate(v, level + 1)
        elif isinstance(item, str) and labels_only and not item.isprintable():
            raise ValueError("unsafe text")

    validate(d, 0)
    return d


def _read(path):
    limit = 8 << 20

    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))

    with open(path, "rb", opener=opener) as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("expected a regular file up to 8 MiB")
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("file too large")
    return raw


def read_document(path, flag):
    """Never follow links or references embedded in an input artifact."""
    try:
        return _decode(_read(Path(path).expanduser()), labels_only=flag in ("--lock", "--intelligence-file"))
    except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Missing or invalid {flag} JSON.",
                             fix="Supply one regular UTF-8 JSON file up to 8 MiB with unique keys and finite values.") from exc


_SHA = re.compile(r"[a-f0-9]{64}")
_BAD = (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError, ZeroDivisionError, RecursionError)


def _check(value):
    if not value:
        raise ValueError("incomplete or conflicting evidence")


def _signature(s):
    _check(s.get("ok", True) is True and s.get("exact", True) is True
           and s["verified_stream"] is True and s["stream_precision"] == "exact"
           and s["finish_reason"] in ("length", "stop"))
    _check(all(type(s[k]) is int and s[k] > 0 for k in ("prompt_tokens", "completion_tokens")))
    _check(all(_SHA.fullmatch(s[k]) for k in ("request_sha256", "sha256", "framed_sha256")))
    _check(s.get("exact_mode", "exact") == "exact"
           and s.get("undrafted_sha256", s["sha256"]) == s["sha256"])
    if "cached_tokens" in s:
        _check(type(s["cached_tokens"]) is int and 0 <= s["cached_tokens"] <= s["prompt_tokens"])
    return tuple(s[k] for k in ("request_sha256", "sha256", "framed_sha256", "prompt_tokens",
                                "completion_tokens", "finish_reason"))


def _decode_sample(run, concurrency):
    """Return a rate and order-independent request/reply signatures for precisely this workload."""
    slots = run["run_config"]["parallel_slots"]
    _check(type(concurrency) is int and type(slots) is int and 1 <= concurrency <= slots)
    if concurrency == 1:
        c1 = run["c1"]
        rate = c1["pooled_tok_s"]
        prompts = c1["prompts"]
        pairs = {k: (*_signature(v), v.get("cached_tokens")) for k, v in prompts.items()}
        _check(pairs and len({p[0] for p in pairs.values()}) == len(pairs))
        _check(all(isinstance(k, str) and k and k.strip() == k and k.isprintable() and p[4] > 1
                   for k, p in pairs.items()))
        _check(type(c1.get("parallel_slots", slots)) is int and c1.get("parallel_slots", slots) == slots)
        times = [s["decode_s"] for s in prompts.values()]
        _check(all(_finite(t) and t > 0 for t in times))
        # Individual decode times can be rounded independently.
        _check(abs(sum(p[4] - 1 for p in pairs.values()) - rate * sum(times))
               <= .0051 * sum(times) + .000051 * len(times) * rate)
    else:
        row, = (r for r in run["concurrency"] if r["concurrency"] == concurrency)
        _check(type(row["concurrency"]) is int and type(row["succeeded"]) is int
               and row["succeeded"] == concurrency and row["agg_method"] == "wall")
        rate = row["agg_tok_s"]
        _check(_finite(row.get("agg_wall_tok_s", rate)) and rate == row.get("agg_wall_tok_s", rate))
        for key, expected in (("parallel_slots", slots), ("peak_active_streams", concurrency)):
            _check(type(row.get(key, expected)) is int and row.get(key, expected) == expected)
        _check(isinstance(row["stream_evidence"], list))
        pairs = sorted((*_signature(s), s.get("cached_tokens")) for s in row["stream_evidence"])
        _check(len(pairs) == len({p[0] for p in pairs}) == concurrency)
        lengths = [p[4] for p in pairs]
        for k, v in (("total_out_tokens", sum(lengths)), ("total_decode_tokens", sum(lengths) - concurrency),
                     ("min_completion_tokens", min(lengths)), ("max_completion_tokens", max(lengths))):
            _check(type(row.get(k, v)) is int and row.get(k, v) == v)
        _check(max(lengths) > 1 and "total_out_tokens" in row and "total_decode_tokens" in row)
        wall = row["wall_s"]
        # The runner stores wall seconds to four decimals and rates to two.
        _check(_finite(wall) and wall > 0 and abs(rate * wall - sum(lengths)) <= .0051 * wall + .000051 * rate)
    _check(_finite(rate) and rate > 0)
    stats = run.get("concurrency_stats", {}).get(f"c{concurrency}", {})
    _check(type(stats.get("concurrency", concurrency)) is int and stats.get("concurrency", concurrency) == concurrency
           and _finite(stats.get("agg_tok_s", rate)) and stats.get("agg_tok_s", rate) == rate)
    return rate, pairs


def matched_draft(receipt, concurrency, *, run=None, model=None):
    """Measured ON/OFF ratio, or None. Never reuse C=1, a different slot count, or a resident control."""
    try:
        _check(type(receipt["fingerprint_schema"]) is int and receipt["fingerprint_schema"] == 2
               and receipt["engine"]["precision"] == "exact")
        metrics = receipt["metrics"]
        active = metrics if run is None else run
        _check(active is metrics or active is metrics.get("opt_in_drafter"))
        allowed = {"reference"} if active is metrics else {"reference", "optional-reference"}
        _check(active["undrafted_control"] in allowed)
        control = metrics["controls"][active["undrafted_control"]]
        on, off = active["run_config"], control["run_config"]
        selection = "primary" if active is metrics else "dflash2"
        _check(on["drafts_disabled"] is False and off["drafts_disabled"] is True
               and on["drafter_selection"] == selection and off["drafter_selection"] == "none")
        _check(on["commit"] == off["commit"] == receipt["engine"]["commit"]
               and re.fullmatch(r"[a-f0-9]{40}", on["commit"]))
        _check(on["thinking_mode"] in ("on", "off") and type(on["context_len"]) is int and on["context_len"] > 0)
        # The capture time and the draft selection itself must be allowed to differ.
        # Keep every hardware, admission, cache and unknown setting in the comparison.
        excluded = {"timestamp_utc", "drafter_selection", "drafts_disabled", "drafter_mode"}
        if on.get("drafter_mode") == "dflash2" and off.get("drafter_mode") == "none":
            for field in ("dflash_policy", "dflash_max_k"):
                if field not in off:
                    excluded.add(field)
        def same_settings(cfg):
            return json.dumps({k: v for k, v in cfg.items() if k not in excluded}, sort_keys=True, allow_nan=False)

        _check(same_settings(on) == same_settings(off))
        _check(control.get("control_kind", active["undrafted_control"]) in (active["undrafted_control"], "undrafted")
               and control.get("resident", False) is False)
        _check(on.get("precision", "exact") == "exact")
        model = model or receipt.get("topology", {}).get("model", {}).get("id") or receipt.get("model", {}).get("slug")
        _check_pair_metadata(receipt, active, control, model)
        a, b = (r["evidence"]["raw_sha256"] for r in (active, control))
        _check(a != b and _SHA.fullmatch(a) and _SHA.fullmatch(b))
        drafted, pairs = _decode_sample(active, concurrency)
        baseline, reference = _decode_sample(control, concurrency)
        _check(pairs == reference and active.get("parity", {}).get("exact_vs_undrafted", True) is True)
        ratio = drafted / baseline
        _check(math.isfinite(ratio) and ratio > 0)
        return dict(speedup_x=ratio, drafted_tok_s=drafted, undrafted_tok_s=baseline, matched=len(pairs),
                    control=active["undrafted_control"], concurrency=concurrency,
                    method="pooled" if concurrency == 1 else "wall")
    except _BAD:
        return None


def _run_rows(run):
    """Keep sibling runs outside the trust boundary of an individual measurement."""
    if isinstance(run, dict):
        yield {k: v for k, v in run.items() if k not in ("controls", "opt_in_drafter")}


def _sources(rows):
    """Walk placements, streams, memory nodes and native stats, wherever the producer stores them."""
    def visit(obj, depth):
        if not isinstance(obj, (dict, list)):
            return
        _check(depth <= 32)
        if isinstance(obj, dict):
            yield obj
            children = obj.values()
        else:
            children = obj
        for value in children:
            if isinstance(value, (list, dict)):
                yield from visit(value, depth + 1)
    for row in rows:
        yield from visit(row, 0)


def _sim_field(key):
    return key == "sim" or "simulate" in key


def _sim_flag(key, value):
    if key == "simulated" and isinstance(value, dict):
        return True
    # C-ABI coordinators serialize u32 flags as numbers. Booleans are used by Zig.
    _check(type(value) in (bool, int))
    return bool(value)


def _valid_guards(rows):
    for row in _sources(rows):
        _check(row.get("publishable", True) is True and row.get("source") not in ("projected", "synthetic")
               and row.get("synthetic", False) is False and row.get("low_power_mode", False) is False)
        for k, value in row.items():
            if _sim_field(k):
                _sim_flag(k, value)
            if "swap" in k.lower() or k in ("wired_limit_mb", "reserve_overflows", "max_mid_pass_growth_bytes",
                                            "mac_reserve_overflows", "mac_max_mid_pass_growth"):
                _check(_finite(value) and value == 0)


def _mask_value(row):
    """Return the explicit mask. A null plan mask denotes the prefix selected by K."""
    def mask(raw):
        _check(isinstance(raw, str) and raw.strip() and len(raw) <= 2048
               and all(part.strip() for part in raw.split(",")))
        return sum(1 << layer for layer in parse_layer_mask_spec(raw, 128))

    values = [mask(row[k]) for k in ("local_layer_mask", "local_mask") if k in row and row[k] is not None]
    if "local_layer_mask_lo" in row or "local_layer_mask_hi" in row:
        lo, hi = (mask(row["local_layer_mask_" + part]) for part in ("lo", "hi"))
        _check(max(lo, hi) < 1 << 64 and all(v in (lo, lo | (hi << 64)) for v in values))
        return lo | (hi << 64)
    if values:
        _check(len(set(values)) == 1)
        return values[0]
    return None


# Everything in a native snapshot participates in the match except these
# measurements and the drafter being tested. New settings default to equality.
_OBSERVATIONS = frozenset("""
    calls rows rpc_calls rpc_rows decode_rpc_calls decode_rpc_rows prefill_rpc_calls prefill_rpcs pingpong_calls
    window_calls window_rows prefill_calls fp8_wire_calls wire_bytes_tx wire_bytes_rx tx_bytes rx_bytes
    draft_tokens_proposed draft_tokens_accepted drafter_accept_rate decode_rounds_total prompt_tokens_total
    generation_tokens_total cached_tokens_total preemptions_total requests_requeued
    dflash_proposals dflash_avg_k dflash_rounds dflash_last_k dflash_max_k dflash_policy
    dspark_avg_accepted dspark_avg_target_k dspark_block dspark_calls dspark_last_target_k dspark_policy
    us_engram us_l0_to_k us_upper_total us_rtx_upper_only us_coord_shared_expert us_mac_gpu us_mac_wall
    us_wire_rtt us_recv_blocked us_lm_head us_dspark us_prefill_lower us_prefill_upper_rtx us_prefill_mac_rpc
    us_overlap_saved avg_decode_mac_gpu_us avg_decode_mac_wall_us avg_decode_wire_rtt_us avg_decode_recv_blocked_us
    avg_rows_per_window avg_net_us avg_mac_gpu_us avg_mac_wall_us avg_inflight_rpcs avg_queue_wait_us rdma_rtt_us
    wall_s agg_tok_s decode_window_s overlap_hidden_ratio cuda_graph_captures cuda_graph_hits
    gpu_alloc_bytes gpu_vram_peak_bytes gpu_vram_used_bytes host_hwm_bytes host_rss_bytes kv_pages_used
    kv_prefix_shared_pages mac_phys_cur_bytes mac_phys_peak_bytes snapshot_bytes mac_metal_active_bytes
    mac_metal_peak_bytes is_decode_delta
""".split())
_SUBCOUNTERS = {
    "cuda_segment_graphs": {"captures", "hits", "misses", "replays"},
    "mac_health": {"moe_calls", "phys_cur_bytes", "phys_peak_bytes", "metal_active_bytes", "metal_peak_bytes"},
    "window_row_buckets": {"b1", "b2_3", "b4_7", "b8_15", "b16p"},
    "row_buckets": {"mac_gpu_us", "mac_wall_us", "net_us", "calls", "rows"},
}
_MEMORY_OBSERVATIONS = frozenset("""
    gpu_vram_peak_gib gpu_vram_per_gpu_gib host_process_hwm_bytes host_rss_hwm_gib host_rss_peak_gib
    mac_phys_footprint_peak_bytes mac_phys_footprint_peak_gb rss_gib rss_peak_bytes undrafted_vram_peak_gib
    vram_peak_gib peak_gib mac_wired_peak_gib samples used_gib rss_peak_gib phys_peak_gib sampled_simultaneous_peak_gib
""".split())
_MASK_FIELDS = {"local_layer_mask", "local_mask", "local_layer_mask_lo", "local_layer_mask_hi"}
_NATIVE_FIELDS = {"afd_stats", "afd_stats_c1", "c1_stats", "concurrency_stats"}


def _pair_identity(row, model, drafted, block="", depth=0):
    _check(depth <= 32 and isinstance(row, dict))
    out = {}
    selection = _mask_value(row)
    if selection is not None:
        out["local_layer_mask"] = selection
    for key, value in row.items():
        if key in _MASK_FIELDS:
            if value is None:
                _check(key == "local_layer_mask" and selection is None)
                out[key] = None
            continue
        if key in ("model", "model_id", "server_model") and isinstance(value, str):
            _check(same_model(model or value, value))
            out[key] = model or value
        elif key in ("active_drafter", "drafter_mode", "drafter"):
            _check(isinstance(value, str) and bool(value) and (value not in ("none", "off")) is drafted)
        elif (isinstance(value, list) and key in ("per_gpu_peak_gib", "gpu_vram_per_gpu_gib", "host_process_hwm_bytes",
                                                 "gpu_alloc_bytes", "gpu_vram_peak_bytes", "gpu_vram_used_bytes")):
            # The measured peaks vary, but the participating processes and devices must agree.
            _check(value and all(_finite(n) and n >= 0 for n in value))
            out[key] = [n > 0 for n in value]
        elif isinstance(value, dict):
            child = block if block in ("memory", "row_buckets") else key
            part = _pair_identity(value, model, drafted, child, depth + 1)
            if part:
                out[key] = part
        elif isinstance(value, list):
            out[key] = [_pair_identity(v, model, drafted, block, depth + 1) if isinstance(v, dict) else v
                        for v in value]
        elif (key not in _OBSERVATIONS and key not in _SUBCOUNTERS.get(block, ())
              and not (block == "memory" and key in _MEMORY_OBSERVATIONS)):
            out[key] = value
    return out


def _native_blocks(row):
    """Stats can live at the document root, under metrics, or under breakdown."""
    for where, source in (("root", row), ("breakdown", row.get("breakdown", {})),
                          ("telemetry", row.get("telemetry", {}))):
        _check(isinstance(source, dict))
        for key in _NATIVE_FIELDS & source.keys():
            data = source[key]
            _check(isinstance(data, dict))
            if key == "concurrency_stats":
                for phase, record in data.items():
                    _check(isinstance(record, dict))
                    yield (where, key, phase), record
            else:
                yield (where, key), data


def _check_pair_metadata(receipt, active, control, model):
    def identity(run, drafted):
        parity = run.get("parity", {})
        _check(parity.get("status", "exact") == "exact" and parity.get("exact_vs_undrafted", True) is True)
        _valid_guards(_run_rows(run))
        cfg = run["run_config"]
        if "drafter_mode" in cfg:
            mode = cfg["drafter_mode"]
            _check(isinstance(mode, str) and mode and (mode not in ("none", "off")) is drafted)
            if cfg["drafter_selection"] == "dflash2":
                _check(mode == "dflash2")
        # Compare root metadata as well as the nested producer-specific records.
        ignored = {"undrafted_control", "control_kind", "peak_vram_gib"}
        if drafted and run is not receipt["metrics"]:
            ignored.update(("id", "name", "hf_repo", "hf_revision", "policy", "block_size", "max_drafts", "third_party"))
        scalars = {k: v for k, v in run.items() if not isinstance(v, (dict, list)) and k not in ignored}
        result = {"run": _pair_identity(scalars, model, drafted)}
        for key in ("config", "plan_identity", "memory", "topology", "rig", "hardware", "telemetry",
                    "placement", "worker_info", "mac_health"):
            if key in run:
                part = _pair_identity(run[key], model, drafted, key)
                if part:
                    result[key] = part
        sections = dict(_native_blocks(run))
        if drafted and run is receipt["metrics"]:
            for path, source in _native_blocks(receipt):
                _valid_guards([source])
                if path in sections:
                    _check(_pair_identity(source, model, True) == _pair_identity(sections[path], model, True))
                else:
                    sections[path] = source
        for path, source in sections.items():
            for key in ("drafter_mode", "active_drafter"):
                if key in source and "drafter_mode" in cfg:
                    _check(source[key] == cfg["drafter_mode"])
            meta = _pair_identity(source, model, drafted)
            if meta:
                result["/".join(path)] = meta
        for key, value in run.items():
            if _sim_field(key) or key in ("trust", "trust_tier"):
                result[key] = value
        return json.dumps(result, sort_keys=True, allow_nan=False)

    _check(evidence_label(*_run_rows(active)) == evidence_label(*_run_rows(control)))
    _check(identity(active, True) == identity(control, False))


def draft_speedup(receipt, concurrency, *, run=None):
    pair = matched_draft(receipt, concurrency, run=run)
    return pair["speedup_x"] if pair else None


_WORKLOAD = {"c1_tok_s": "decode_c1", **{f"c{c}_agg_tok_s": f"decode_c{c}_aggregate" for c in (2, 4, 8, 16)},
             "prefill_8k_tok_s": "prefill_cold_8192", "prefill_32k_tok_s": "prefill_cold_32768"}


def _projection(pred, axis, sp):
    dc = pred.get("decode_c1", {})
    if axis == "c1_tok_s":
        record = dc.get("speculative") or dc.get("base")
        path = "decode_c1." + ("speculative" if dc.get("speculative") else "base") + ".tok_s"
    elif axis.startswith("c"):
        c = axis[1:axis.index("_")]
        record = pred.get("decode_batch", {}).get(c) if int(c) <= sp.get("slots", 0) else None
        path = f"decode_batch.{c}.tok_s"
    else:
        tokens = 8192 if axis == "prefill_8k_tok_s" else 32768
        record = next((p for p in pred.get("prefill", []) if p.get("prompt_tokens") == tokens), None)
        if sp.get("context_tokens", 0) < tokens:
            record = None
        path = f"prefill[prompt_tokens={tokens}].cold_tok_s"
    value = (record or {}).get("cold_tok_s" if axis.startswith("prefill") else "tok_s")
    band = (record or {}).get("band_pct")
    if not (_finite(value) and value > 0 and _finite(band) and band >= 0 and pred.get("source") == "predicted"):
        return dict(source="unavailable", value=None, band_pct=None, metric_path=None, receipt_id=None, draft_speedup=None)
    return dict(source="projected", value=value, band_pct=band, metric_path="predicted_benchmark." + path,
                calibration_tier=pred.get("calibration_tier"), priors_version=pred.get("priors_version"),
                receipt_id=None, draft_speedup=None)


# A missing nullable component must not silently match an explicit "not applicable".
_JOIN = """model model_revision engine_revision kernel_fingerprint precision quant_cuda quant_mac
execution_topology gpu_arch gpu_sku gpus total_vram_gib mac_sku mac_count mac_ram_gib link_class link_topology
ep_transport local_layers rank1_local_layers local_layer_mask context_tokens slots kv_budget_mode kv_pool_tokens
offload_mode drafter wire_format prompt_epoch workload""".split()
_CAPS = ("usable_vram_gib", "mac_wired_cap_gib", "split_policy", "tp")


def identity_matches(expected, observed):
    """Strict typed equality of known workload components, ignoring unrelated extension fields."""
    try:
        keys = _JOIN + [k for k in _CAPS if k in expected or k in observed]
        if not all(type(expected[k]) is type(observed[k]) and observed[k] == expected[k] for k in keys):
            return False
        if expected["precision"] != "exact" or expected["execution_topology"] not in ("split", "standalone_mac", "standalone_gpu"):
            return False
        gpus, macs = expected["gpus"], expected["mac_count"]
        if (gpus not in (0, 1, 2) or macs not in (0, 1, 2) or expected.get("tp", gpus) != gpus
                or (not gpus) != (expected["execution_topology"] == "standalone_mac")
                or (not macs) != (expected["execution_topology"] == "standalone_gpu")
                or (expected["ep_transport"] is None) != (macs < 2)
                or expected["workload"] not in _WORKLOAD.values()):
            return False
        if expected["rank1_local_layers"] is not None and (
                gpus != 2 or expected["rank1_local_layers"] < expected["local_layers"] or expected["local_layer_mask"] is not None):
            return False
        nullable = {"local_layer_mask", "rank1_local_layers"}
        if expected["mac_count"] < 2:
            nullable.add("ep_transport")
        if expected["execution_topology"] != "split":
            nullable.update(("link_topology", "link_class", "wire_format"))
            nullable.update(("gpu_sku", "gpu_arch", "quant_cuda") if not expected["gpus"] else ("mac_sku", "quant_mac"))
        for k in keys:
            v = expected[k]
            if v is None and k in nullable:
                continue
            if k in ("context_tokens", "slots", "kv_pool_tokens", "gpus", "mac_count", "local_layers", "rank1_local_layers", "tp"):
                if type(v) is not int or v < int(k in ("context_tokens", "slots", "kv_pool_tokens")):
                    return False
            elif k.endswith("_gib"):
                if not _finite(v) or v < 0:
                    return False
            elif not isinstance(v, str) or not v.strip() or not v.isprintable() or v.lower() in ("unknown", "auto"):
                return False
        return True
    except _BAD:
        return False


def _expected(row, model, req, release):
    hw, sp = row["hardware"], row["split"]
    return dict(
        model=row["model"], model_revision=model.get("model_revision") or model.get("hf_revision"),
        kernel_fingerprint=model.get("kernel_fingerprint"), engine_revision=release.get("engine_revision"),
        prompt_epoch=release.get("prompt_epoch"), precision="exact", wire_format=row.get("wire_format"),
        quant_cuda=model.get("quant_cuda", row["quant"]) if hw["gpus"] else None,
        quant_mac=model.get("quant_mac", row["quant"]) if hw["mac_count"] else None,
        execution_topology=req["execution_topology"], gpu_sku=req.get("gpu_sku"), mac_sku=req.get("mac_sku"),
        link_class=req.get("link_class"), split_policy=row["topology"]["policy"], tp=hw["gpus"],
        offload_mode=row["resolved_offload"], drafter=row.get("resolved_drafter"),
        **{k: hw.get(k) for k in ("gpu_arch", "gpus", "total_vram_gib", "usable_vram_gib", "mac_count",
                                 "mac_ram_gib", "mac_wired_cap_gib", "link_topology", "ep_transport")},
        **{k: sp.get(k) for k in ("local_layers", "rank1_local_layers", "local_layer_mask", "context_tokens",
                                 "slots", "kv_budget_mode", "kv_pool_tokens")},
    )


@lru_cache(maxsize=1)
def _coordinator_ids():
    """Resolve only unambiguous names declared in the shipped catalog."""
    names = {}
    for item in Catalog.load().public_models(include_lab=False):
        for key in ("slug", "upstream_repo", "coordinator_model_id"):
            if key in item:
                names.setdefault(item[key].lower(), set()).add(item["slug"])
    return {key: next(iter(slugs)) for key, slugs in names.items() if len(slugs) == 1}


def same_model(model, value):
    """Accept a literal ID or two names for the same checkpoint in the catalog."""
    if not all(isinstance(x, str) and x and x.strip() == x and x.isprintable() for x in (value, model)):
        return False
    if value == model:
        return True
    if not (model.isascii() and value.isascii()):
        return False
    try:
        aliases = _coordinator_ids()
        return aliases[model.lower()] == aliases[value.lower()]
    except (HybridAFDError, OSError, KeyError, ValueError):
        return False


def evidence_label(*rows):
    """Use the same provenance flags for plans, receipt replays, and live snapshots."""
    sim = False
    try:
        for row in _sources(rows):
            if row.get("synthetic", False) is not False or row.get("source") == "synthetic":
                return "SYNTH"
            tags = row.get("tags")
            names = [row.get("id"), row.get("short_name"), *(tags if isinstance(tags, list) else [])]
            for k, v in row.items():
                if _sim_field(k) and _sim_flag(k, v):
                    sim = True
            if (row.get("source") in ("sim", "simulated", "sim_cap")
                    or any(re.search(r"(^|[-_ ])sim(?:ulated)?(?:$|[-_ 0-9])", x, re.I)
                           for x in names if isinstance(x, str))):
                sim = True
    except _BAD:
        return "UNVERIFIED"
    return "SIM" if sim else ""


def _receipt_rows(doc):
    yield {key: value for key, value in doc.items() if key != "metrics"}
    metrics = doc.get("metrics")
    yield from _run_rows(metrics)
    if isinstance(metrics, dict):
        yield from _run_rows(metrics.get("opt_in_drafter"))


def receipt_label(doc):
    return evidence_label(*_receipt_rows(doc))


def receipt_origin(doc):
    """Require explicit trust before a measurement can replace a prediction."""
    rows = tuple(_receipt_rows(doc))
    label = evidence_label(*rows)
    if label in ("SYNTH", "UNVERIFIED") or any(
            o.get("publishable", True) is not True or o.get("source") == "projected" for o in _sources(rows)):
        return "test_only"
    if label == "SIM":
        return "sim" if doc.get("trust") == "sim_cap" else "sim_unverified"
    return "measured" if doc.get("trust") == "verified_native" else "unverified"


def _guards(doc, expected, run):
    """Require a release pin independent of the receipt and positive guard evidence."""
    cfg = run["run_config"]
    _valid_guards(_run_rows(run))
    _check(run.get("synthetic", False) is False and run.get("publishable", True) is True
           and _SHA.fullmatch(run["evidence"]["raw_sha256"]) and cfg["thinking_mode"] in ("on", "off"))
    _check(doc["schema"] == BENCHMARK_SCHEMA and doc.get("certified") is True
           and type(doc.get("fingerprint_schema")) is int and doc["fingerprint_schema"] == 2
           and _SHA.fullmatch(doc["kernel_fingerprint"]) and doc["kernel_fingerprint"] == expected["kernel_fingerprint"]
           and doc["engine"]["precision"] == "exact"
           and doc["engine"]["commit"] == cfg["commit"] == expected["engine_revision"]
           and re.fullmatch(r"[a-f0-9]{40}", cfg["commit"]))
    _check(type(cfg["parallel_slots"]) is int and type(cfg["context_len"]) is int
           and cfg["parallel_slots"] == expected["slots"] and cfg["context_len"] == expected["context_tokens"]
           and cfg["drafts_disabled"] is (expected["drafter"] == "off"))
    topo = doc.get("topology", {})
    declared = topo.get("model", {})
    for name in ("id", "slug"):
        if name in declared:
            _check(same_model(expected["model"], declared[name]))
    sources = [doc.get("config", {}), cfg, topo.get("placement", {}), run.get("hardware", {})]
    for container in (doc, run):
        for _, stats in _native_blocks(container):
            _valid_guards([stats])
            sources.extend(_sources([stats]))
    for source in sources:
        _check(source.get("source") not in ("projected", "synthetic"))
        for field in ("active_drafter", "drafter_mode"):
            if field in source:
                value = source[field]
                _check(isinstance(value, str) and value and (value in ("off", "none")) is cfg["drafts_disabled"])
                if "drafter_mode" in cfg:
                    _check(value == cfg["drafter_mode"])
        mask = _mask_value(source)
        if "local_layer_mask" in source and source["local_layer_mask"] is None:
            _check(mask is None and expected["local_layer_mask"] is None)
        if mask is not None:
            want = _mask_value(expected)
            if expected["local_layer_mask"] is None:
                # Native prefix placements report a bit per local layer.
                count = expected["local_layers"]
                _check(type(count) is int and 0 <= count <= 128)
                want = (1 << count) - 1
            _check(mask == want)
        for field in expected.keys() & source.keys() - {"model", "workload", "local_layer_mask"}:
            _check(type(source[field]) is type(expected[field]) and source[field] == expected[field])
        for field in ("model", "model_id", "server_model"):
            if field in source:
                _check(same_model(expected["model"], source[field]))
        for field, other in (("parallel_slots", "slots"), ("max_slots", "slots"), ("context_len", "context_tokens"),
                             ("max_context", "context_tokens")):
            if field in source:
                _check(type(source[field]) is type(expected[other]) and source[field] == expected[other])
    selection = "none" if cfg["drafts_disabled"] else ("primary" if run is doc["metrics"] else "dflash2")
    _check(cfg["drafter_selection"] == selection
           and (selection != "dflash2" or expected["drafter"] == "dflash2"))
    parity = run["parity"]
    _check(parity["status"] == "exact")
    for k, v in parity.items():
        if "exact" in k or k == "matched" or k.endswith("_matched"):
            _check(v is True or re.fullmatch(r"([1-9][0-9]*)/\1", str(v)))
    if not cfg["drafts_disabled"]:
        _check(run["parity"]["exact_vs_undrafted"] is True)
    memory = run["memory"]
    swaps = [memory[k] for k in ("swap_mb", "system_swap_used_mb", "swap_used_mb") if k in memory]
    _check(swaps and all(_finite(v) and v == 0 for v in swaps))
    gpu_cap = 0
    gpu_count = mac_count = 0
    for node in memory["nodes"]:
        cap, peak = node["cap_gib"], node["peak_gib"]
        _check(_finite(cap) and _finite(peak) and 0 < peak <= cap)
        if node["kind"] == "metal":
            _check(cap == expected["mac_wired_cap_gib"])
            mac_count += 1
        elif node["kind"] == "cuda":
            peaks = node.get("per_gpu_peak_gib", [peak])
            _check(isinstance(peaks, list) and peaks and all(_finite(p) and 0 < p <= cap / len(peaks) for p in peaks))
            _check(cap * expected["gpus"] == expected["total_vram_gib"] * len(peaks))
            gpu_count += len(peaks)
            gpu_cap += cap
        else:
            raise ValueError("unknown memory node")
    _check(gpu_count == expected["gpus"] and mac_count == expected["mac_count"]
           and gpu_cap == expected["total_vram_gib"])
    return dict(swap_used_mb=0, parity="exact", precision="exact")


def _sample(doc, run, axis):
    prefix = "metrics." if run is doc["metrics"] else "metrics.opt_in_drafter."
    if axis.startswith("c"):
        c = int(axis[1:axis.index("_")])
        rate, _ = _decode_sample(run, c)
        path = "c1.pooled_tok_s" if c == 1 else f"concurrency[concurrency={c}].agg_tok_s"
        return rate, prefix + path, draft_speedup(doc, c, run=run)
    size = "8k" if axis == "prefill_8k_tok_s" else "32k"
    _check(run["run_config"]["context_len"] >= int(size[:-1]) * 1024)
    data = run["context"][size]
    cold, warm = (data["stream_evidence"][phase] for phase in ("cold", "warm"))
    _check(data["cold_warm_exact"] is True and _signature(cold) == _signature(warm)
           and type(data["prompt_tokens"]) is int
           and cold["prompt_tokens"] == data["prompt_tokens"] == int(size[:-1]) * 1024
           and type(cold["cached_tokens"]) is int and type(data["cold_cached_tokens"]) is int
           and cold["cached_tokens"] == data["cold_cached_tokens"] == 0
           and type(warm["cached_tokens"]) is int and 0 < warm["cached_tokens"] <= cold["prompt_tokens"]
           and type(data.get("warm_cached_tokens", warm["cached_tokens"])) is int
           and data.get("warm_cached_tokens", warm["cached_tokens"]) == warm["cached_tokens"])
    for k, value in (("request_sha256", cold["request_sha256"]), ("cold_sha256", cold["sha256"]),
                     ("warm_sha256", warm["sha256"])):
        _check(data.get(k, value) == value)
    value = data["cold_prefill_tok_s"]
    _check(_finite(value) and value > 0)
    return value, prefix + f"context.{size}.cold_prefill_tok_s", None


@lru_cache(maxsize=32)
def _receipt(path, stamp):
    # Never cache decisions. Reuse decoded, read-only public files within a grid build.
    raw = _read(path)
    doc = unpack(_decode(raw))
    _check(isinstance(doc["engine"], dict) and isinstance(doc["metrics"], dict))
    _check(doc["schema"] == BENCHMARK_SCHEMA and re.fullmatch(r"[a-zA-Z0-9_.+-]+", doc["id"]))
    return doc, hashlib.sha256(raw).hexdigest()


def _public_receipts(model):
    root = REPO_ROOT / "benchmarks" / "receipts"
    for name in dict.fromkeys(model.get("measured_receipts", [])):
        if not isinstance(name, str) or not re.fullmatch(r"benchmarks/receipts/[a-zA-Z0-9_.+-]+\.json", name):
            continue
        path = REPO_ROOT / name
        try:
            if path.resolve().parent != root or path.is_symlink():
                continue
            st = path.stat()
            doc, sha = _receipt(path, (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
            origin = receipt_origin(doc)
        except (OSError, RuntimeError, *_BAD):
            continue
        yield name, doc, sha, origin


def preset_simulated(model, reference):
    """Return a display hint only. Absence of SIM markers cannot certify a native measurement."""
    return next((origin.startswith("sim") for path, _, _, origin in _public_receipts(model)
                 if path == reference and origin != "test_only"), None)


def projected_axes(row):
    pred = row.get("predicted_benchmark", {})
    return {axis: _projection(pred, axis, row.get("split", {})) for axis in _WORKLOAD}


def add_evidence(row, model, request, release):
    """Attach each supported axis independently. Ranking always uses the original prediction."""
    axes = row["evidence"] = projected_axes(row)
    if not row["fits"] or not row.get("topology"):
        return
    expected = _expected(row, model, request, release)
    row["receipt_context"] = []
    _join(axes, row["receipt_context"], expected, model, release)


def _join(axes, context, expected, model, release):
    hits = {k: [] for k in axes}
    for name, doc, sha, origin in _public_receipts(model):
        if origin == "test_only":
            continue
        info = dict(receipt_id=doc["id"], path=name, sha256=sha, simulated=origin.startswith("sim"),
                    status="unverified")
        context.append(info)
        if (origin not in ("sim", "measured") or not release.get("version")
                or doc["engine"].get("version") != release["version"]):
            continue
        info["status"] = "identity_mismatch"
        for run in (doc.get("metrics"), (doc.get("metrics") or {}).get("opt_in_drafter")):
            if not isinstance(run, dict):
                continue
            actual = run.get("plan_identity", doc.get("plan_identity"))
            if not isinstance(actual, dict):
                continue
            for axis in axes:
                key = dict(expected, workload=_WORKLOAD[axis])
                observed = actual.get("workload")
                if isinstance(observed, dict):
                    observed = observed.get(axis)
                if not identity_matches(key, dict(actual, workload=observed)):
                    continue
                try:
                    guards = _guards(doc, key, run)
                    value, metric_path, gain = _sample(doc, run, axis)
                    if origin == "sim":
                        guards["simulated"] = _sim_caps(doc, key)
                except _BAD:
                    continue
                info["status"] = "matched"
                hits[axis].append(dict(source=origin, value=value, band_pct=None, receipt_id=doc["id"],
                                       metric_path=metric_path, guards=guards, identity=key, draft_speedup=gain))
    for axis, records in hits.items():
        if len(records) > 1:
            axes[axis]["reason"] = "conflicting_receipts"
        if len(records) > 1 and model.get("canonical_receipt_id"):
            records = [r for r in records if r["receipt_id"] == model["canonical_receipt_id"]]
        if len(records) == 1:
            axes[axis] = records[0]


def _sim_caps(doc, key):
    caps = []
    for node in doc["topology"]["nodes"]:
        if node.get("simulated"):
            sim = node["simulated"]
            host, cap = sim["host_device"], sim["cap_gib"]
            _check(isinstance(host, str) and host.isprintable() and len(host) <= 160 and "/" not in host)
            _check(node["kind"] in ("cuda", "metal"))
            limit = key["mac_wired_cap_gib"] if node["kind"] == "metal" else key["total_vram_gib"] / key["gpus"]
            _check(_finite(cap) and limit == cap)
            caps.append(dict(host_device=host, cap_gib=cap, kind=node["kind"]))
    _check(caps)
    return caps


def report_measurement(catalog, view, row, axis, metric):
    """Resolve a local report's claim through the same independently pinned public receipt join."""
    identity = axis.get("identity")
    if not isinstance(identity, dict):
        return None
    try:
        model, = (m for m in catalog.public_models(include_lab=False) if m["slug"] == view["model"])
        release = catalog.release
        _check(identity["model"] == view["model"] and identity["model_revision"] == view["model_revision"]
               == (model.get("model_revision") or model.get("hf_revision")))
        _check(identity["engine_revision"] == release["engine_revision"] and identity["prompt_epoch"] == release["prompt_epoch"]
               and identity["kernel_fingerprint"] == model["kernel_fingerprint"] and identity["workload"] == _WORKLOAD[metric])
        _check(all(identity[k] == row[k] for k in ("quant_cuda", "quant_mac", "local_layers")))
        _check(identity["local_layer_mask"] == row["local_mask"] and all(k in identity for k in _CAPS))
        hw = view["hardware"]
        _check(bool(hw.get("simulated")) == (axis["source"] == "sim"))
        for key, field in (("gpu", "gpu_sku"), ("mac", "mac_sku"), ("link", "link_class"),
                           ("vram_gib", "total_vram_gib"), ("mac_ram_gib", "mac_ram_gib")):
            _check(hw[key] == identity[field])
        for key, field in (("gpu_count", "gpus"), ("mac_count", "mac_count"), ("precision", "precision")):
            _check(hw.get(key, identity[field]) == identity[field])
        axes = {metric: {}}
        _join(axes, [], {k: identity[k] for k in [*_JOIN, *_CAPS]}, model, release)
        hit = axes[metric]
        if hit["source"] == axis["source"] and hit["receipt_id"] == axis["receipt_id"]:
            return hit
    except _BAD:
        pass
    return None
