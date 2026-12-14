# SPDX-License-Identifier: Apache-2.0
"""Strict, bounded evaluation event parsing shared by writers and terminal readers."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime

from . import EVAL_PROGRESS_SCHEMA

MAX_BYTES = 8192
EVENTS = set(
    "run_start config_start s1_progress s1_config_done s2_progress s2_suite_done pairwise hw flag run_done".split()
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse_event(raw: bytes) -> dict:
    """Parse one complete UTF-8 line. The caller buffers incomplete input."""
    require(
        isinstance(raw, bytes) and len(raw) <= MAX_BYTES and raw.endswith(b"\n") and b"\n" not in raw[:-1],
        "invalid evaluation event framing",
    )

    def pairs(kvs):
        out = dict(kvs)
        require(len(kvs) == len(out), "duplicate key")
        return out

    def finite(s):
        v = float(s)
        require(math.isfinite(v), "non-finite number")
        return v

    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_float=finite, parse_constant=finite)
    except (RecursionError, OverflowError) as exc:
        raise ValueError("invalid evaluation event") from exc
    validate(doc)
    return doc


def _safe_tree(value, depth=0):
    require(depth <= 24, "excessive nesting")
    if isinstance(value, str):
        require(not re.search(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u202a-\u202e\u2066-\u2069]", value), "control text")
    elif isinstance(value, list):
        for child in value:
            _safe_tree(child, depth + 1)
    elif isinstance(value, dict):
        for key, child in value.items():
            require(isinstance(key, str) and not key.startswith("significant"), "invalid evaluation field")
            _safe_tree(key, depth + 1)
            _safe_tree(child, depth + 1)
    elif type(value) is int:
        require(-(2**63) <= value < 2**63, "unbounded integer")
    elif type(value) is float:
        require(math.isfinite(value), "non-finite evaluation value")
    else:
        require(value is None or type(value) is bool, "non-JSON evaluation field")


def text(value, optional=False):
    if not (optional and value is None):
        require(isinstance(value, str) and value.strip(), "expected a nonempty label")


def suites(rows):
    require(isinstance(rows, list), "expected suites")
    ids = set()
    for row in rows:
        has(row, "id n")
        text(row["id"])
        count(row["n"])
        require(row["id"] not in ids and row["n"] > 0, "duplicate or empty suite")
        ids.add(row["id"])


def has(obj, keys):
    require(isinstance(obj, dict) and set(keys.split()) <= obj.keys(), "missing fields: " + keys)


def count(n, bound=None):
    require(type(n) is int and n >= 0 and (bound is None or n <= bound), "invalid count")


def num(x, lo=0, hi=None, optional=False):
    if x is None and optional:
        return
    require(type(x) in (float, int) and math.isfinite(x) and x >= lo and (hi is None or x <= hi), "invalid number")


def interval(v, lo=0, hi=None):
    require(isinstance(v, list) and len(v) == 2, "invalid interval")
    num(v[0], lo, hi)
    num(v[1], v[0], hi)


def path(p):
    require(
        isinstance(p, str) and all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part) for part in p.split("/")),
        "unsafe relative path",
    )


def digest(s):
    require(isinstance(s, str) and re.fullmatch(r"[a-f0-9]{64}", s), "invalid sha256")


def binary_stats(e, n):
    has(e, "passes wilson95 vs_base")
    count(e["passes"], n)
    interval(e["wilson95"], hi=1)
    d = e["vs_base"]
    if d is None:
        require(
            e.get("p_holm") is None and e.get("delta_pp") is None and e.get("delta_ci95_pp") is None, "unpaired effect"
        )
        return
    has(d, "base_only cand_only mcnemar_p_raw")
    count(d["base_only"], n - e["passes"])
    count(d["cand_only"], e["passes"])
    num(d["mcnemar_p_raw"], hi=1)


def validate(e):
    has(e, "schema event seq ts_utc run_id stage config")
    _safe_tree(e)
    require(e["schema"] == EVAL_PROGRESS_SCHEMA, "unsupported event schema")
    text(e["run_id"])
    if "synthetic" in e:
        require(type(e["synthetic"]) is bool, "invalid origin flag")
    if e.get("synthetic"):
        require(e.get("publishable") is not True, "synthetic evidence cannot be published")
    count(e["seq"])
    ts = e["ts_utc"]
    require(isinstance(ts, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", ts), "timestamp")
    datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
    evt, stage, config = e["event"], e["stage"], e["config"]
    require(isinstance(evt, str) and evt, "event name")
    require(stage is None or (type(stage) is int and stage in (1, 2)), "stage")
    require(config is None or (isinstance(config, str) and config), "config id")
    if evt not in EVENTS:
        return False
    if evt in ("run_start", "run_done"):
        require(stage is None and config is None, "run-level envelope")
    if evt.startswith(("s1_", "s2_")) or evt == "config_start":
        require(
            config and stage in (1, 2) and (evt == "config_start" or evt.startswith(f"s{stage}_")),
            "configuration envelope",
        )
    if evt == "run_start":
        has(e, "model hardware base floor roster suites holm_family emitter corpus_sha256")
        has(e["hardware"], "gpu vram_gib mac mac_ram_gib link")
        for key in ("model", "base", "emitter"):
            text(e[key])
        for key in ("gpu", "mac", "link"):
            text(e["hardware"][key], optional=True)
        for key in ("vram_gib", "mac_ram_gib"):
            num(e["hardware"][key], optional=True)
        roster = e["roster"]
        require(isinstance(roster, list), "invalid roster")
        for name in roster:
            text(name)
        require(
            len(roster) == len(set(roster))
            and e["base"] in roster
            and (e["floor"] is None or (e["floor"] in roster and e["floor"] != e["base"])),
            "roster",
        )
        digest(e["corpus_sha256"])
        for family in ("holm_family", "stage2_holm_family"):
            if family in e:
                f = e[family]
                has(f, "id m scope")
                count(f["m"])
                text(f["id"])
                text(f["scope"])
        suites(e["suites"])
    elif evt == "config_start":
        has(e, "quant_cuda quant_mac local_layers local_mask role twin_of")
        require(e["role"] in ("base", "floor", "candidate"), "role")
        count(e["local_layers"])
        for key in ("quant_cuda", "quant_mac"):
            text(e[key])
        text(e["twin_of"], optional=True)
        require(e["local_mask"] is None or isinstance(e["local_mask"], str), "mask")
        if stage == 1:
            count(e.get("positions_total"))
        else:
            require(e.get("suites"), "empty suite roster")
            suites(e["suites"])
    elif evt.startswith("s1_"):
        has(
            e,
            "positions_done positions_total prompts_done prompts_total prompt alignment kl_lb_mean "
            "kl_lb_prompt_eq kl_imputed_mean kl_lb_ci95 n_eff top1_agree_pct max_kl floor exercised floor_verdict interim",
        )
        for noun in ("positions", "prompts"):
            count(e[noun + "_total"])
            count(e[noun + "_done"], e[noun + "_total"])
        text(e["prompt"], optional=evt == "s1_config_done")
        a = e["alignment"]
        has(a, "aligned dropped misaligned length_mismatch nll_aligned")
        for k in ("aligned", "dropped", "misaligned", "length_mismatch", "nll_aligned"):
            count(a[k])
        require(a["nll_aligned"] <= a["aligned"] <= e["positions_done"], "alignment")
        for k in ("kl_lb_mean", "kl_lb_prompt_eq", "kl_imputed_mean"):
            num(e[k], optional=True)
        num(e["n_eff"], hi=e["prompts_done"], optional=True)
        num(e["top1_agree_pct"], hi=100, optional=True)
        if e["kl_lb_ci95"] is not None:
            interval(e["kl_lb_ci95"])
            require(e["prompts_done"] >= 2, "one cluster interval")
        if e["floor"] is not None:
            has(e["floor"], "kl_lb_mean kl_lb_ci95")
            num(e["floor"]["kl_lb_mean"], optional=True)
            if e["floor"]["kl_lb_ci95"] is not None:
                interval(e["floor"]["kl_lb_ci95"])
        if e["max_kl"] is not None:
            has(e["max_kl"], "value prompt position share_of_lb")
            count(e["max_kl"]["position"])
            text(e["max_kl"]["prompt"])
            num(e["max_kl"]["value"], optional=True)
            num(e["max_kl"]["share_of_lb"], hi=1, optional=True)
        has(e["exercised"], "int8_prefill max_chunk_rows")
        require(e["exercised"]["int8_prefill"] is None or type(e["exercised"]["int8_prefill"]) is bool, "path flag")
        if e["exercised"]["max_chunk_rows"] is not None:
            count(e["exercised"]["max_chunk_rows"])
        require(e["floor_verdict"] in ("inside_floor", "above_floor", "no_ci"), "floor verdict")
        if e["floor_verdict"] != "no_ci":
            require(e["kl_lb_ci95"] and e["floor"] and e["floor"]["kl_lb_ci95"], "unsupported floor call")
        require(e["interim"] is (evt == "s1_progress"), "interim")
        if evt == "s1_config_done":
            has(e, "capture_path capture_sha256")
            path(e["capture_path"])
            digest(e["capture_sha256"])
    elif evt == "s2_progress":
        has(e, "suite done total done_source scored")
        text(e["suite"])
        count(e["total"])
        count(e["done"], e["total"])
        require(e["done_source"] in ("samples", "request_counter") and type(e["scored"]) is bool, "source")
        if e["scored"]:
            require(e["done_source"] == "samples" and e["done"] > 0, "unscored counter")
            binary_stats(e, e["done"])
        else:
            require(
                all(
                    e.get(k) is None
                    for k in ("passes", "wilson95", "vs_base", "score", "p_holm", "delta_pp", "delta_ci95_pp")
                ),
                "invented score",
            )
    elif evt == "s2_suite_done":
        has(e, "suite n score mde_pp samples_path")
        text(e["suite"])
        count(e["n"])
        require(e["n"] > 0, "empty suite")
        binary_stats(e, e["n"])
        num(e["score"], hi=1)
        require(abs(e["score"] - e["passes"] / e["n"]) <= 0.00000051, "score")
        path(e["samples_path"])
        has(e["mde_pp"], "psi_10 psi_15 alpha power")
        for key in ("psi_10", "psi_15"):
            num(e["mde_pp"][key], hi=100, optional=True)
        for key in ("alpha", "power"):
            num(e["mde_pp"][key], hi=1)
        if e.get("delta_ci95_pp") is not None:
            interval(e["delta_ci95_pp"], -100, 100)
        require(e.get("p_holm") is None, "no adjusted values before family closes")
    elif evt == "pairwise":
        require(stage in (1, 2) and config is None, "pairwise stage")
        has(e, "family pairs")
        has(e["family"], "id m")
        text(e["family"]["id"])
        count(e["family"]["m"])
        skipped = e["family"].get("eliminated_hypotheses", 0)
        count(skipped, e["family"]["m"])
        require(stage == 2 or not skipped, "unknown screen eliminations")
        require(isinstance(e["pairs"], list) and 0 < len(e["pairs"]) <= e["family"]["m"] - skipped, "pair batch")
        for pair in e["pairs"]:
            has(pair, "a b a_wins b_wins ties p_raw p_holm verdict")
            if stage == 1:
                has(pair, "delta_prompt_eq")
            text(pair["a"])
            text(pair["b"])
            require(pair["a"] != pair["b"], "self contrast")
            if stage == 2:
                text(pair.get("suite"))
                num(pair.get("delta_pp"), -100, 100)
            else:
                num(pair["delta_prompt_eq"], -math.inf, optional=True)
            for k in ("a_wins", "b_wins", "ties"):
                count(pair[k])
            num(pair["p_raw"], hi=1)
            num(pair["p_holm"], lo=pair["p_raw"], hi=1)
            require(
                pair["verdict"] in ("no_call", "clears_holm", "identical_by_construction", "tautological"),
                "test verdict",
            )
            if pair["verdict"] == "clears_holm":
                require(pair["p_holm"] < 0.05, "raw-only claim")
    elif evt == "flag":
        has(e, "kind severity at text")
        require(
            e["kind"] in ("outlier", "dominant_prompt", "dropped", "swap", "stale")
            and e["severity"] in ("info", "warn", "fault")
            and isinstance(e["text"], str)
            and len(e["text"]) <= 48,
            "bad flag",
        )
    elif evt == "hw":
        has(
            e,
            "swap_status swap_used_mb vram_used_gib vram_total_gib mac_wired_gib mac_wired_cap_gib tok_s drafter_mode",
        )
        for k in ("swap_used_mb", "vram_used_gib", "vram_total_gib", "mac_wired_gib", "mac_wired_cap_gib", "tok_s"):
            num(e[k], optional=True)
        text(e["drafter_mode"], optional=True)
        mb = e["swap_used_mb"]
        require(e["swap_status"] == ("NOT_VERIFIED" if mb is None else "PASS" if mb == 0 else "FAIL"), "swap guard")
    elif evt == "run_done":
        has(e, "status reason report_paths")
        require(e["status"] in ("ok", "failed", "aborted") and isinstance(e["report_paths"], list), "status")
        text(e["reason"], optional=True)
        for p in e["report_paths"]:
            path(p)
    return True
