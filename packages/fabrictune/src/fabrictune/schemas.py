# SPDX-License-Identifier: Apache-2.0
"""Schema constants and fail-closed validators for all 6 fabrictune v1 JSON contracts."""
from __future__ import annotations

import re
import sys
from typing import Any

HARDWARE_RECEIPT_SCHEMA = "fabrictune.hardware_receipt.v1"
LINK_BASELINE_SCHEMA = "fabrictune.link_baseline.v1"
TUNING_TABLE_SCHEMA = "fabrictune.tuning_table.v1"
PLACEMENT_PLAN_SCHEMA = "fabrictune.placement_plan.v1"
PREDICTED_BENCHMARK_SCHEMA = "fabrictune.predicted_benchmark.v1"
MODEL_INTELLIGENCE_SCHEMA = "fabrictune.model_intelligence.v1"

ALL_SCHEMAS: dict[str, str] = {
    "hardware_receipt": HARDWARE_RECEIPT_SCHEMA,
    "link_baseline": LINK_BASELINE_SCHEMA,
    "tuning_table": TUNING_TABLE_SCHEMA,
    "placement_plan": PLACEMENT_PLAN_SCHEMA,
    "predicted_benchmark": PREDICTED_BENCHMARK_SCHEMA,
    "model_intelligence": MODEL_INTELLIGENCE_SCHEMA,
}

_SHA256_RX = re.compile(r"^[0-9a-f]{64}$")
_UTC_ISO_RX = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
_SKU_ID_RX = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)+$")
_HTTP_URL_RX = re.compile(r"^https?://[^\s]+$")

VALID_VENDORS = frozenset({"apple", "nvidia", "amd", "intel", "cpu"})
VALID_LINK_CLASSES = frozenset({"1gbe", "2.5gbe", "10gbe", "25gbe", "40g_usb4", "80g_tb5", "100gbe", "tb5_pcie_100gbe"})
VALID_SHARD_AXES = frozenset({"none", "tp", "pp", "ep", "dp", "layer", "offload"})
VALID_RETENTION_SOURCES = frozenset({"cited_eval", "heuristic_default"})
VALID_PREDICTION_TIERS = frozenset({"lock_digest", "sku_only", "arch_fallback"})
_ALLOWED_CEILING_KEYS = frozenset({
    "dram_floor_GB_s",
    "dram_probe_window_ms",
    "dram_probe_buffer_mib",
    "fp16_tflops",
    "bf16_tflops",
    "fp8_tflops",
    "fp4_tflops",
    "int8_tflops",
    "tflops_by_path",
    "grouped_gemm_occupancy",
})


def _is_num(v: Any) -> bool:
    return type(v) in (int, float) and -sys.float_info.max <= v <= sys.float_info.max


def _is_pos_num(v: Any) -> bool:
    return _is_num(v) and float(v) > 0.0


def _is_nonneg_num(v: Any) -> bool:
    return _is_num(v) and float(v) >= 0.0


def _is_opt_pos_num(v: Any) -> bool:
    return v is None or _is_pos_num(v)


def validate_hardware_receipt(doc: Any) -> list[str]:
    """Validate a `fabrictune.hardware_receipt.v1` document (fail closed)."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["hardware_receipt must be a JSON object"]
    if doc.get("schema") != HARDWARE_RECEIPT_SCHEMA:
        errors.append(f"schema must be {HARDWARE_RECEIPT_SCHEMA!r}, got {doc.get('schema')!r}")

    sku_id = doc.get("sku_id")
    if not isinstance(sku_id, str) or not _SKU_ID_RX.fullmatch(sku_id):
        errors.append(f"sku_id must match snake_case identifier, got {sku_id!r}")
    if not isinstance(doc.get("device_name"), str) or not doc["device_name"].strip():
        errors.append("device_name must be a non-empty string")
    if doc.get("vendor") not in VALID_VENDORS:
        errors.append(f"vendor must be one of {sorted(VALID_VENDORS)}, got {doc.get('vendor')!r}")
    if not isinstance(doc.get("arch"), str) or not doc["arch"].strip():
        errors.append("arch must be a non-empty string")
    cores = doc.get("gpu_cores_or_sms")
    if isinstance(cores, bool) or not isinstance(cores, int) or cores <= 0:
        errors.append(f"gpu_cores_or_sms must be a positive integer, got {cores!r}")

    prov = doc.get("provenance")
    if not isinstance(prov, dict):
        errors.append("provenance must be an object")
    else:
        src = prov.get("source")
        if not isinstance(src, str) or not (src == "lab_native" or src.startswith("cloud_burst:") or src == "user_local"):
            errors.append(f"provenance.source must be 'lab_native', 'user_local', or 'cloud_burst:...', got {src!r}")
        ts = prov.get("measured_at_utc")
        if not isinstance(ts, str) or not _UTC_ISO_RX.fullmatch(ts):
            errors.append(f"provenance.measured_at_utc must be UTC ISO-8601 Z timestamp, got {ts!r}")
        for req_s in ("os", "driver_or_sdk"):
            if not isinstance(prov.get(req_s), str) or not prov[req_s].strip():
                errors.append(f"provenance.{req_s} must be a non-empty string")
        for opt_n in ("power_limit_w", "default_tdp_w", "boost_clock_mhz"):
            if prov.get(opt_n) is not None and not _is_pos_num(prov.get(opt_n)):
                errors.append(f"provenance.{opt_n} must be positive number or null")
        for opt_b in ("ecc_enabled", "low_power_mode"):
            if prov.get(opt_b) is not None and not isinstance(prov.get(opt_b), bool):
                errors.append(f"provenance.{opt_b} must be bool or null")
        wl = prov.get("iogpu_wired_limit_mb")
        if wl is not None and (isinstance(wl, bool) or not isinstance(wl, int) or wl < 0):
            errors.append("provenance.iogpu_wired_limit_mb must be non-negative int or null")

    large_pool_opt_in = False
    ggo_weight_pool_experts: int | None = None
    ggo_stage_fp: float | None = None
    ceil = doc.get("ceilings")
    if not isinstance(ceil, dict):
        errors.append("ceilings must be an object")
    else:
        extra_ceil_keys = sorted(set(ceil.keys()) - _ALLOWED_CEILING_KEYS)
        if extra_ceil_keys:
            errors.append(f"ceilings contains disallowed extra keys (no host-specific fields): {extra_ceil_keys}")
        if not _is_pos_num(ceil.get("dram_floor_GB_s")):
            errors.append("ceilings.dram_floor_GB_s must be positive")
        win_ms = ceil.get("dram_probe_window_ms")
        if not _is_num(win_ms) or float(win_ms) < 5.0:
            errors.append(f"ceilings.dram_probe_window_ms must be >= 5.0, got {win_ms!r}")
        buf_mib = ceil.get("dram_probe_buffer_mib")
        if not _is_num(buf_mib) or not (64.0 <= float(buf_mib) <= 512.0):
            errors.append(f"ceilings.dram_probe_buffer_mib must be in [64, 512], got {buf_mib!r}")
        if not _is_pos_num(ceil.get("fp16_tflops")):
            errors.append("ceilings.fp16_tflops must be positive")
        for tf_k in ("bf16_tflops", "fp8_tflops", "fp4_tflops", "int8_tflops"):
            if not _is_opt_pos_num(ceil.get(tf_k)):
                errors.append(f"ceilings.{tf_k} must be positive number or null")

        if "tflops_by_path" in ceil and ceil["tflops_by_path"] is not None:
            tbp = ceil["tflops_by_path"]
            if not isinstance(tbp, dict):
                errors.append("ceilings.tflops_by_path must be an object or null")
            elif doc.get("vendor") == "nvidia" or "ptx_tc" in tbp:
                clt_sup = tbp.get("cublaslt_supported")
                if clt_sup is not None and not isinstance(clt_sup, bool):
                    errors.append("ceilings.tflops_by_path.cublaslt_supported must be a bool")
                ptx = tbp.get("ptx_tc")
                if not isinstance(ptx, dict):
                    errors.append("ceilings.tflops_by_path.ptx_tc must be an object")
                else:
                    if not _is_pos_num(ptx.get("fp16")):
                        errors.append("ceilings.tflops_by_path.ptx_tc.fp16 must be positive")
                    for pk in ("bf16", "fp8", "fp4", "int8"):
                        if not _is_opt_pos_num(ptx.get(pk)):
                            errors.append(f"ceilings.tflops_by_path.ptx_tc.{pk} must be positive or null")
                clt = tbp.get("cublaslt_dense")
                if clt_sup is False and clt is not None:
                    errors.append("ceilings.tflops_by_path.cublaslt_dense must be null when cublaslt_supported is false")
                elif clt_sup is True and not isinstance(clt, dict):
                    errors.append("ceilings.tflops_by_path.cublaslt_dense must be an object when cublaslt_supported is true")
                if clt is not None:
                    if not isinstance(clt, dict):
                        errors.append("ceilings.tflops_by_path.cublaslt_dense must be an object or null")
                    else:
                        has_any = False
                        for ck in ("fp16", "bf16", "fp8"):
                            if ck in clt and clt.get(ck) is not None:
                                if not _is_pos_num(clt.get(ck)):
                                    errors.append(f"ceilings.tflops_by_path.cublaslt_dense.{ck} must be positive")
                                else:
                                    has_any = True
                        if not has_any:
                            errors.append("ceilings.tflops_by_path.cublaslt_dense must contain at least one positive dtype ceiling")
            else:
                nax_sup = tbp.get("nax_supported")
                if nax_sup is not None and not isinstance(nax_sup, bool):
                    errors.append("ceilings.tflops_by_path.nax_supported must be a bool")
                sg = tbp.get("simdgroup")
                if not isinstance(sg, dict):
                    errors.append("ceilings.tflops_by_path.simdgroup must be an object")
                else:
                    if not _is_pos_num(sg.get("fp16")):
                        errors.append("ceilings.tflops_by_path.simdgroup.fp16 must be positive")
                    if not _is_opt_pos_num(sg.get("bf16")):
                        errors.append("ceilings.tflops_by_path.simdgroup.bf16 must be positive or null")
                nax = tbp.get("matmul2d_nax")
                if nax_sup is False and nax is not None:
                    errors.append("ceilings.tflops_by_path.matmul2d_nax must be null when nax_supported is false")
                elif nax_sup is True and not isinstance(nax, dict):
                    errors.append("ceilings.tflops_by_path.matmul2d_nax must be an object when nax_supported is true")
                if nax is not None:
                    if not isinstance(nax, dict):
                        errors.append("ceilings.tflops_by_path.matmul2d_nax must be an object or null")
                    else:
                        if not _is_pos_num(nax.get("fp16")):
                            errors.append("ceilings.tflops_by_path.matmul2d_nax.fp16 must be positive")
                        if not _is_opt_pos_num(nax.get("bf16")):
                            errors.append("ceilings.tflops_by_path.matmul2d_nax.bf16 must be positive or null")

        if "grouped_gemm_occupancy" in ceil and ceil["grouped_gemm_occupancy"] is not None:
            ggo = ceil["grouped_gemm_occupancy"]
            if not isinstance(ggo, dict):
                errors.append("ceilings.grouped_gemm_occupancy must be an object or null")
            else:
                is_nv_ggo = doc.get("vendor") == "nvidia"
                if "large_pool_opt_in" in ggo and ggo["large_pool_opt_in"] is not None:
                    if not isinstance(ggo["large_pool_opt_in"], bool):
                        errors.append("ceilings.grouped_gemm_occupancy.large_pool_opt_in must be a bool")
                    else:
                        large_pool_opt_in = ggo["large_pool_opt_in"]
                elif is_nv_ggo:
                    errors.append("ceilings.grouped_gemm_occupancy.large_pool_opt_in is required for NVIDIA receipts")
                if "stage_footprint_mib" in ggo and ggo["stage_footprint_mib"] is not None:
                    if not _is_pos_num(ggo["stage_footprint_mib"]):
                        errors.append("ceilings.grouped_gemm_occupancy.stage_footprint_mib must be positive")
                    else:
                        ggo_stage_fp = float(ggo["stage_footprint_mib"])
                elif is_nv_ggo:
                    errors.append("ceilings.grouped_gemm_occupancy.stage_footprint_mib is required for NVIDIA receipts")
                sh = ggo.get("shape")
                if not isinstance(sh, dict):
                    errors.append("ceilings.grouped_gemm_occupancy.shape must be an object")
                else:
                    for ik in ("num_experts", "topk", "hidden", "inter"):
                        iv = sh.get(ik)
                        if isinstance(iv, bool) or not isinstance(iv, int) or iv <= 0:
                            errors.append(f"ceilings.grouped_gemm_occupancy.shape.{ik} must be a positive int")
                    if "weight_pool_experts" in sh and sh["weight_pool_experts"] is not None:
                        wpe = sh["weight_pool_experts"]
                        if isinstance(wpe, bool) or not isinstance(wpe, int) or wpe <= 0:
                            errors.append("ceilings.grouped_gemm_occupancy.shape.weight_pool_experts must be a positive int")
                        else:
                            ggo_weight_pool_experts = wpe
                    elif is_nv_ggo:
                        errors.append("ceilings.grouped_gemm_occupancy.shape.weight_pool_experts is required for NVIDIA receipts")
                    if not isinstance(sh.get("dtype"), str) or not sh["dtype"].strip():
                        errors.append("ceilings.grouped_gemm_occupancy.shape.dtype must be a non-empty string")
                # NVIDIA grouped-GEMM pool footprint bands (default 256E/2048x512 BF16+FP8 probe geometry):
                #   - <= 64 experts: standard <= 512 MiB cap; large_pool_opt_in must be false.
                #   - 65..87 experts: transitional band that still fits <= 512 MiB when large_pool_opt_in is false,
                #     or opt-in (512, 2048] MiB when large_pool_opt_in is true.
                #   - > 87 experts: exceeds 512 MiB stage footprint; large_pool_opt_in MUST be true.
                if large_pool_opt_in and (ggo_weight_pool_experts is None or ggo_weight_pool_experts <= 64):
                    errors.append(
                        "ceilings.grouped_gemm_occupancy.large_pool_opt_in requires shape.weight_pool_experts > 64"
                    )
                if is_nv_ggo and ggo_weight_pool_experts is not None and ggo_weight_pool_experts > 87 and not large_pool_opt_in:
                    errors.append(
                        "ceilings.grouped_gemm_occupancy.large_pool_opt_in must be true when NVIDIA weight_pool_experts > 87"
                    )
                pts = ggo.get("points")
                if not isinstance(pts, dict) or not pts:
                    errors.append("ceilings.grouped_gemm_occupancy.points must be a non-empty object")
                else:
                    is_nv = doc.get("vendor") == "nvidia"
                    for pk, pv in pts.items():
                        if not isinstance(pv, dict):
                            errors.append(f"ceilings.grouped_gemm_occupancy.points.{pk} must be an object")
                            continue
                        mt = pv.get("m_total")
                        if isinstance(mt, bool) or not isinstance(mt, int) or mt <= 0:
                            errors.append(f"ceilings.grouped_gemm_occupancy.points.{pk}.m_total must be a positive int")
                        for rk in ("rows_per_expert", "active_tflops"):
                            if not _is_pos_num(pv.get(rk)):
                                errors.append(f"ceilings.grouped_gemm_occupancy.points.{pk}.{rk} must be positive")
                        if is_nv:
                            nv_keys = ("cublaslt_bf16_tflops", "cublaslt_fp8_tflops", "ptx_tc_tflops")
                            for nk in nv_keys:
                                if not _is_opt_pos_num(pv.get(nk)):
                                    errors.append(f"ceilings.grouped_gemm_occupancy.points.{pk}.{nk} must be positive or null")
                            if not any(_is_pos_num(pv.get(nk)) for nk in nv_keys):
                                errors.append(
                                    f"ceilings.grouped_gemm_occupancy.points.{pk} must contain at least one positive CUDA path TFLOPS"
                                )
                        else:
                            if not _is_pos_num(pv.get("simdgroup_tflops")):
                                errors.append(f"ceilings.grouped_gemm_occupancy.points.{pk}.simdgroup_tflops must be positive")
                            if not _is_opt_pos_num(pv.get("matmul2d_nax_tflops")):
                                errors.append(f"ceilings.grouped_gemm_occupancy.points.{pk}.matmul2d_nax_tflops must be positive or null")

    ver = doc.get("verification")
    if not isinstance(ver, dict):
        errors.append("verification must be an object")
    else:
        if ver.get("parity_0ulp_ok") is not True:
            errors.append(f"verification.parity_0ulp_ok must be true, got {ver.get('parity_0ulp_ok')!r}")
        sha = ver.get("parity_0ulp_sha256")
        if not isinstance(sha, str) or not _SHA256_RX.fullmatch(sha):
            errors.append("verification.parity_0ulp_sha256 must be a 64-hex lowercase SHA-256")
        fp = ver.get("probe_footprint_mib")
        if large_pool_opt_in and ggo_weight_pool_experts is not None and ggo_weight_pool_experts > 64:
            if not _is_pos_num(fp) or not (512.0 < float(fp) <= 2048.0):
                errors.append(
                    f"verification.probe_footprint_mib must be in (512, 2048] when large_pool_opt_in is true, got {fp!r}"
                )
        else:
            if not _is_pos_num(fp) or float(fp) > 512.0:
                errors.append(f"verification.probe_footprint_mib must be in (0, 512], got {fp!r}")
        if ggo_stage_fp is not None and _is_pos_num(fp) and float(fp) + 1e-6 < ggo_stage_fp:
            errors.append(
                f"verification.probe_footprint_mib ({fp!r}) must be >= grouped_gemm_occupancy.stage_footprint_mib ({ggo_stage_fp!r})"
            )
        core_fp = ver.get("core_probe_footprint_mib")
        if core_fp is not None and (not _is_pos_num(core_fp) or float(core_fp) > 512.0):
            errors.append(f"verification.core_probe_footprint_mib must be in (0, 512] or null, got {core_fp!r}")
        wu = ver.get("warmup_ms")
        if not _is_num(wu) or float(wu) < 650.0:
            errors.append(f"verification.warmup_ms must be >= 650, got {wu!r}")
        cv = ver.get("cv_pct")
        if not _is_nonneg_num(cv) or float(cv) >= 1.5:
            errors.append(f"verification.cv_pct must be in [0, 1.5), got {cv!r}")

    return errors


def validate_link_baseline(doc: Any) -> list[str]:
    """Validate a `fabrictune.link_baseline.v1` document (fail closed)."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["link_baseline must be a JSON object"]
    if doc.get("schema") != LINK_BASELINE_SCHEMA:
        errors.append(f"schema must be {LINK_BASELINE_SCHEMA!r}, got {doc.get('schema')!r}")
    classes = doc.get("classes")
    if not isinstance(classes, dict) or not classes:
        errors.append("classes must be a non-empty object")
        return errors
    for cid, spec in classes.items():
        if cid not in VALID_LINK_CLASSES:
            errors.append(f"unknown link class {cid!r}; expected one of {sorted(VALID_LINK_CLASSES)}")
            continue
        if not isinstance(spec, dict):
            errors.append(f"classes.{cid} must be an object")
            continue
        for k in ("nominal_gbps", "expected_bw_bidir_GB_s", "expected_rtt_p50_us", "max_healthy_rtt_us"):
            if not _is_pos_num(spec.get(k)):
                errors.append(f"classes.{cid}.{k} must be positive")
        mtu = spec.get("default_mtu")
        if isinstance(mtu, bool) or not isinstance(mtu, int) or mtu < 576:
            errors.append(f"classes.{cid}.default_mtu must be an int >= 576")
    return errors


def validate_tuning_table(doc: Any) -> list[str]:
    """Validate a generic `fabrictune.tuning_table.v1` document."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["tuning_table must be a JSON object"]
    if doc.get("schema") != TUNING_TABLE_SCHEMA:
        errors.append(f"schema must be {TUNING_TABLE_SCHEMA!r}, got {doc.get('schema')!r}")
    if not isinstance(doc.get("sku_id"), str) or not doc["sku_id"].strip():
        errors.append("sku_id must be a non-empty string")
    if not isinstance(doc.get("backend"), str) or not doc["backend"].strip():
        errors.append("backend must be a non-empty string")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        errors.append("entries must be a list")
    else:
        for idx, ent in enumerate(entries):
            if not isinstance(ent, dict):
                errors.append(f"entries[{idx}] must be an object")
                continue
            for sfield in ("op", "shape_key"):
                if not isinstance(ent.get(sfield), str) or not ent[sfield].strip():
                    errors.append(f"entries[{idx}].{sfield} must be a non-empty string")
            if isinstance(ent.get("batch"), bool) or not isinstance(ent.get("batch"), int) or ent["batch"] <= 0:
                errors.append(f"entries[{idx}].batch must be a positive int")
            if not isinstance(ent.get("cfg"), dict):
                errors.append(f"entries[{idx}].cfg must be an object")
            if not _is_pos_num(ent.get("median_us")):
                errors.append(f"entries[{idx}].median_us must be positive")
            if not isinstance(ent.get("parity_ok"), bool):
                errors.append(f"entries[{idx}].parity_ok must be a bool")
    return errors


def validate_predicted_benchmark(doc: Any) -> list[str]:
    """Validate an engine-agnostic `fabrictune.predicted_benchmark.v1` document."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["predicted_benchmark must be a JSON object"]
    if doc.get("schema") != PREDICTED_BENCHMARK_SCHEMA:
        errors.append(f"schema must be {PREDICTED_BENCHMARK_SCHEMA!r}, got {doc.get('schema')!r}")
    if doc.get("source") != "predicted":
        errors.append(f"source must be 'predicted', got {doc.get('source')!r}")
    tier = doc.get("calibration_tier")
    if tier not in VALID_PREDICTION_TIERS:
        errors.append(f"calibration_tier must be one of {sorted(VALID_PREDICTION_TIERS)}, got {tier!r}")

    dc1 = doc.get("decode_c1")
    if not isinstance(dc1, dict):
        errors.append("decode_c1 must be an object")
    else:
        base = dc1.get("base")
        if not isinstance(base, dict) or not _is_pos_num(base.get("tok_s")) or not _is_pos_num(base.get("band_pct")):
            errors.append("decode_c1.base must contain positive tok_s and band_pct")
        spec = dc1.get("speculative")
        if spec is not None:
            if not isinstance(spec, dict):
                errors.append("decode_c1.speculative must be an object or null")
            else:
                for k in ("tok_s", "band_pct", "accept_prior", "accept_band_pct"):
                    if not _is_pos_num(spec.get(k)):
                        errors.append(f"decode_c1.speculative.{k} must be positive")

    dbatch = doc.get("decode_batch")
    if not isinstance(dbatch, dict):
        errors.append("decode_batch must be an object")
    else:
        for ck, cv in dbatch.items():
            if not str(ck).isdigit() or int(ck) <= 0:
                errors.append(f"decode_batch key {ck!r} must be a positive integer string")
            if not isinstance(cv, dict) or not _is_pos_num(cv.get("tok_s")) or not _is_pos_num(cv.get("band_pct")):
                errors.append(f"decode_batch[{ck!r}] must contain positive tok_s and band_pct")

    pf = doc.get("prefill")
    if not isinstance(pf, list):
        errors.append("prefill must be a list")
    else:
        for idx, row in enumerate(pf):
            if not isinstance(row, dict):
                errors.append(f"prefill[{idx}] must be an object")
                continue
            pt = row.get("prompt_tokens")
            if isinstance(pt, bool) or not isinstance(pt, int) or pt <= 0:
                errors.append(f"prefill[{idx}].prompt_tokens must be a positive int")
            for k in ("cold_tok_s", "cold_ttft_s", "band_pct"):
                if not _is_pos_num(row.get(k)):
                    errors.append(f"prefill[{idx}].{k} must be positive")
            for k in ("warm_ttft_s", "warm_band_pct"):
                if row.get(k) is not None and not _is_pos_num(row.get(k)):
                    errors.append(f"prefill[{idx}].{k} must be positive or null")

    nmem = doc.get("node_memory_gib")
    if not isinstance(nmem, dict) or not nmem:
        errors.append("node_memory_gib must be a non-empty object")
    else:
        for nid, mv in nmem.items():
            if not isinstance(nid, str) or not nid.strip():
                errors.append("node_memory_gib keys must be non-empty node IDs")
            if not isinstance(mv, dict):
                errors.append(f"node_memory_gib[{nid!r}] must be an object")
                continue
            if not _is_nonneg_num(mv.get("device_peak_gib")):
                errors.append(f"node_memory_gib[{nid!r}].device_peak_gib must be non-negative")
            if mv.get("host_rss_gib") is not None and not _is_nonneg_num(mv.get("host_rss_gib")):
                errors.append(f"node_memory_gib[{nid!r}].host_rss_gib must be non-negative or null")
            if not _is_pos_num(mv.get("band_pct")):
                errors.append(f"node_memory_gib[{nid!r}].band_pct must be positive")

    if "theoretical_bound" in doc and doc["theoretical_bound"] is not None:
        tb = doc["theoretical_bound"]
        if not isinstance(tb, dict):
            errors.append("theoretical_bound must be an object or null")
        else:
            if tb.get("decode_c1_base_tok_s") is not None and not _is_pos_num(tb.get("decode_c1_base_tok_s")):
                errors.append("theoretical_bound.decode_c1_base_tok_s must be positive or null")
            tpf = tb.get("prefill")
            if tpf is not None:
                if not isinstance(tpf, list):
                    errors.append("theoretical_bound.prefill must be a list or null")
                else:
                    for idx, row in enumerate(tpf):
                        if not isinstance(row, dict):
                            errors.append(f"theoretical_bound.prefill[{idx}] must be an object")
                            continue
                        pt = row.get("prompt_tokens")
                        if isinstance(pt, bool) or not isinstance(pt, int) or pt <= 0:
                            errors.append(f"theoretical_bound.prefill[{idx}].prompt_tokens must be positive int")
                        for k in ("bound_tok_s", "bound_ttft_s"):
                            if not _is_pos_num(row.get(k)):
                                errors.append(f"theoretical_bound.prefill[{idx}].{k} must be positive")
    return errors


def validate_placement_plan(doc: Any) -> list[str]:
    """Validate an engine-agnostic `fabrictune.placement_plan.v1` document."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["placement_plan must be a JSON object"]
    if doc.get("schema") != PLACEMENT_PLAN_SCHEMA:
        errors.append(f"schema must be {PLACEMENT_PLAN_SCHEMA!r}, got {doc.get('schema')!r}")
    if not isinstance(doc.get("adapter"), str) or not doc["adapter"].strip():
        errors.append("adapter must be a non-empty string")
    sha = doc.get("inputs_sha256")
    if not isinstance(sha, str) or not _SHA256_RX.fullmatch(sha):
        errors.append("inputs_sha256 must be a 64-hex lowercase SHA-256")

    nodes = doc.get("nodes")
    node_ids: set[str] = set()
    if not isinstance(nodes, list) or not nodes:
        errors.append("nodes must be a non-empty list")
    else:
        for idx, n in enumerate(nodes):
            if not isinstance(n, dict):
                errors.append(f"nodes[{idx}] must be an object")
                continue
            nid = n.get("id")
            if not isinstance(nid, str) or not nid.strip():
                errors.append(f"nodes[{idx}].id must be a non-empty string")
            else:
                node_ids.add(nid)
            if not isinstance(n.get("role"), str) or not n["role"].strip():
                errors.append(f"nodes[{idx}].role must be a non-empty string")
            if "tuning_digest" in n and n["tuning_digest"] is not None:
                td = n["tuning_digest"]
                if not isinstance(td, dict):
                    errors.append(f"nodes[{idx}].tuning_digest must be an object or null")

    links = doc.get("links")
    if not isinstance(links, list):
        errors.append("links must be a list")
    else:
        for idx, lk in enumerate(links):
            if not isinstance(lk, dict):
                errors.append(f"links[{idx}] must be an object")
                continue
            for ep in ("src", "dst"):
                if not isinstance(lk.get(ep), str) or not lk[ep].strip():
                    errors.append(f"links[{idx}].{ep} must be a non-empty string")

    assignments = doc.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        errors.append("assignments must be a non-empty list")
    else:
        for idx, asg in enumerate(assignments):
            if not isinstance(asg, dict):
                errors.append(f"assignments[{idx}] must be an object")
                continue
            nid = asg.get("node")
            if not isinstance(nid, str) or (node_ids and nid not in node_ids):
                errors.append(f"assignments[{idx}].node {nid!r} must reference a declared node id")
            if not isinstance(asg.get("layers"), str) or not asg["layers"].strip():
                errors.append(f"assignments[{idx}].layers must be a non-empty range string")
            sh = asg.get("shard")
            if not isinstance(sh, dict):
                errors.append(f"assignments[{idx}].shard must be an object")
            else:
                if sh.get("axis") not in VALID_SHARD_AXES:
                    errors.append(f"assignments[{idx}].shard.axis invalid: {sh.get('axis')!r}")
                rank = sh.get("rank")
                world = sh.get("world")
                if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                    errors.append(f"assignments[{idx}].shard.rank must be non-negative int")
                if isinstance(world, bool) or not isinstance(world, int) or world <= 0:
                    errors.append(f"assignments[{idx}].shard.world must be positive int")
                elif isinstance(rank, int) and rank >= world:
                    errors.append(f"assignments[{idx}].shard.rank ({rank}) must be < world ({world})")

    if "predicted_benchmark" in doc and doc["predicted_benchmark"] is not None:
        pb_errs = validate_predicted_benchmark(doc["predicted_benchmark"])
        errors.extend(f"predicted_benchmark.{e}" for e in pb_errs)

    if not isinstance(doc.get("adapter_config"), dict):
        errors.append("adapter_config must be an object")
    return errors


def validate_model_intelligence(doc: Any) -> list[str]:
    """Validate a `fabrictune.model_intelligence.v1` registry document."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["model_intelligence must be a JSON object"]
    if doc.get("schema") != MODEL_INTELLIGENCE_SCHEMA:
        errors.append(f"schema must be {MODEL_INTELLIGENCE_SCHEMA!r}, got {doc.get('schema')!r}")
    if "staleness_days" in doc and (type(doc["staleness_days"]) is not int or doc["staleness_days"] < 0):
        errors.append("staleness_days must be a nonnegative integer")
    defaults = doc.get("heuristic_tier_retention_defaults", {})
    if not isinstance(defaults, dict) or any(not _is_pos_num(v) or v > 1.05 for v in defaults.values()):
        errors.append("heuristic_tier_retention_defaults must contain factors in (0, 1.05]")

    domains = doc.get("domains")
    if not isinstance(domains, dict) or "composite" not in domains:
        errors.append("domains must be an object containing at least 'composite'")
        return errors
    for dname, dspec in domains.items():
        if not isinstance(dspec, dict):
            errors.append(f"domains.{dname} must be an object")
            continue
        for k in ("source_id", "scale_id"):
            if not isinstance(dspec.get(k), str) or not dspec[k].strip():
                errors.append(f"domains.{dname}.{k} must be a non-empty string")

    models = doc.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("models must be a non-empty mapping keyed by canonical repo_id")
        return errors

    if not isinstance(domains["composite"], dict):
        return errors
    comp_source = domains["composite"].get("source_id")
    comp_scale = domains["composite"].get("scale_id")

    for repo_id, entry in models.items():
        if not isinstance(repo_id, str) or "/" not in repo_id:
            errors.append(f"model key {repo_id!r} must be a canonical 'org/repo' identifier")
            continue
        if not isinstance(entry, dict):
            errors.append(f"models[{repo_id!r}] must be an object")
            continue
        status = entry.get("status")
        if status not in ("ranked", "unranked"):
            errors.append(f"models[{repo_id!r}].status must be 'ranked' or 'unranked', got {status!r}")
        ref_q = entry.get("reference_quant")
        if not isinstance(ref_q, str) or not ref_q.strip():
            errors.append(f"models[{repo_id!r}].reference_quant must be a non-empty string")
        for req_s in ("source_id", "scale_id", "license_note"):
            if not isinstance(entry.get(req_s), str) or not entry[req_s].strip():
                errors.append(f"models[{repo_id!r}].{req_s} must be a non-empty string")
        if not isinstance(entry.get("source_url"), str) or not _HTTP_URL_RX.fullmatch(entry["source_url"]):
            errors.append(f"models[{repo_id!r}].source_url must be a valid http(s) URL")
        ret_at = entry.get("retrieved_at_utc")
        if not isinstance(ret_at, str) or not _UTC_ISO_RX.fullmatch(ret_at):
            errors.append(f"models[{repo_id!r}].retrieved_at_utc must be UTC ISO-8601 Z timestamp")

        scores = entry.get("scores")
        if not isinstance(scores, dict):
            errors.append(f"models[{repo_id!r}].scores must be an object")
        else:
            for domain, value in scores.items():
                if value is not None and not _is_nonneg_num(value):
                    errors.append(f"models[{repo_id!r}].scores[{domain!r}] must be finite and nonnegative")
            if status == "ranked":
                # Ranked entries MUST match the canonical composite source/scale and have benchmark_date_utc.
                if entry.get("source_id") != comp_source or entry.get("scale_id") != comp_scale:
                    errors.append(
                        f"models[{repo_id!r}] source/scale ({entry.get('source_id')}/{entry.get('scale_id')}) "
                        f"!= canonical composite ({comp_source}/{comp_scale})"
                    )
                bdate = entry.get("benchmark_date_utc")
                if not isinstance(bdate, str) or not _UTC_ISO_RX.fullmatch(bdate):
                    errors.append(f"models[{repo_id!r}].benchmark_date_utc must be UTC ISO-8601 Z for ranked models")
                if not _is_nonneg_num(scores.get("composite")):
                    errors.append(f"models[{repo_id!r}].scores.composite must be a number for ranked models")
            else:
                if not isinstance(entry.get("unranked_reason"), str) or not entry["unranked_reason"].strip():
                    errors.append(f"models[{repo_id!r}].unranked_reason must explain why status is 'unranked'")

        ret = entry.get("retention")
        if not isinstance(ret, dict) or not ret:
            errors.append(f"models[{repo_id!r}].retention must be a non-empty object")
        else:
            if isinstance(ref_q, str) and ref_q in ret:
                ref_entry = ret[ref_q]
                ref_fac = ref_entry.get("factor") if isinstance(ref_entry, dict) else None
                if not isinstance(ref_entry, dict) or not _is_num(ref_fac) or abs(float(ref_fac) - 1.0) > 1e-9:
                    errors.append(f"models[{repo_id!r}].retention[{ref_q!r}].factor must equal 1.000")
            else:
                errors.append(f"models[{repo_id!r}].retention must include reference_quant {ref_q!r}")
            for qk, qv in ret.items():
                if not isinstance(qv, dict):
                    errors.append(f"models[{repo_id!r}].retention[{qk!r}] must be an object")
                    continue
                fac = qv.get("factor")
                if not _is_pos_num(fac) or float(fac) > 1.05:
                    errors.append(f"models[{repo_id!r}].retention[{qk!r}].factor must be in (0, 1.05]")
                rsrc = qv.get("retention_source")
                if not isinstance(rsrc, str) or rsrc not in VALID_RETENTION_SOURCES:
                    errors.append(f"models[{repo_id!r}].retention[{qk!r}].retention_source invalid: {rsrc!r}")
                if rsrc == "cited_eval":
                    if not isinstance(qv.get("source_url"), str) or not _HTTP_URL_RX.fullmatch(qv["source_url"]):
                        errors.append(f"models[{repo_id!r}].retention[{qk!r}] cited_eval requires source_url")
                    if not isinstance(qv.get("benchmark_date_utc"), str) or not _UTC_ISO_RX.fullmatch(qv["benchmark_date_utc"]):
                        errors.append(f"models[{repo_id!r}].retention[{qk!r}] cited_eval requires benchmark_date_utc")

    return errors
