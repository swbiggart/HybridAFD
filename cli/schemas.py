# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for HybridAFD persisted JSON artifact schemas.

Every persisted public JSON artifact carries one uniform top-level envelope key:
    "schema": "hybridafd.<domain>.v1"

All parsers and validators fail closed on missing or unknown schema identifiers.
"""
from __future__ import annotations

from packages.eval_contracts import (
    EVAL_PROGRESS_SCHEMA,
    FINALIST_DECK_SCHEMA,
    QUANT_QUALITY_CAPTURE_SCHEMA,
    QUANT_QUALITY_REPORT_SCHEMA,
)

ASSETS_MANIFEST_SCHEMA = "hybridafd.assets_manifest.v1"
BASELINES_SCHEMA = "hybridafd.baselines.v1"
BENCH_RUN_SCHEMA = "hybridafd.bench_run.v1"
BENCHMARK_SCHEMA = "hybridafd.benchmark.v1"
CATALOG_SCHEMA = "hybridafd.catalog.v1"
CLI_SCHEMA = "hybridafd.cli.v1"
EXTERNAL_REF_SCHEMA = "hybridafd.external_ref.v1"
HARDWARE_RECEIPT_SCHEMA = "hybridafd.hardware_receipt.v1"
KERNEL_SEARCH_SCHEMA = "hybridafd.kernel_search.v1"
LINK_BASELINE_SCHEMA = "hybridafd.link_baseline.v1"
MODEL_INTELLIGENCE_SCHEMA = "hybridafd.model_intelligence.v1"
PLACEMENT_PLAN_SCHEMA = "hybridafd.placement_plan.v1"
PREDICTED_BENCHMARK_SCHEMA = "hybridafd.predicted_benchmark.v1"
PROFILE_PACK_SCHEMA = "hybridafd.profile_pack.v1"
PROMPTS_SCHEMA = "hybridafd.prompts.v1"
ROOFLINE_RECEIPT_SCHEMA = "hybridafd.roofline_receipt.v1"
STANDALONE_BASELINE_SCHEMA = "hybridafd.standalone_baseline.v1"
TELEMETRY_FIXTURE_SCHEMA = "hybridafd.telemetry_fixture.v1"
TOPOLOGY_SCHEMA = "hybridafd.topology.v1"
TUNING_SCHEMA = "hybridafd.tuning.v1"
TUNING_SWEEP_LOG_SCHEMA = "hybridafd.tuning_sweep_log.v1"

FIDELITY_PARETO_SCHEMA = "hybridafd.fidelity_pareto.v1"
PLAN_DECISION_SCHEMA = "hybridafd.plan_decision.v1"
ALL_SCHEMAS: dict[str, str] = {
    "eval_progress": EVAL_PROGRESS_SCHEMA,
    "fidelity_pareto": FIDELITY_PARETO_SCHEMA,
    "finalist_deck": FINALIST_DECK_SCHEMA,
    "plan_decision": PLAN_DECISION_SCHEMA,
    "quant_quality_capture": QUANT_QUALITY_CAPTURE_SCHEMA,
    "quant_quality_report": QUANT_QUALITY_REPORT_SCHEMA,
    "assets_manifest": ASSETS_MANIFEST_SCHEMA,
    "baselines": BASELINES_SCHEMA,
    "bench_run": BENCH_RUN_SCHEMA,
    "benchmark": BENCHMARK_SCHEMA,
    "catalog": CATALOG_SCHEMA,
    "cli": CLI_SCHEMA,
    "external_ref": EXTERNAL_REF_SCHEMA,
    "hardware_receipt": HARDWARE_RECEIPT_SCHEMA,
    "kernel_search": KERNEL_SEARCH_SCHEMA,
    "link_baseline": LINK_BASELINE_SCHEMA,
    "model_intelligence": MODEL_INTELLIGENCE_SCHEMA,
    "placement_plan": PLACEMENT_PLAN_SCHEMA,
    "predicted_benchmark": PREDICTED_BENCHMARK_SCHEMA,
    "profile_pack": PROFILE_PACK_SCHEMA,
    "prompts": PROMPTS_SCHEMA,
    "roofline_receipt": ROOFLINE_RECEIPT_SCHEMA,
    "standalone_baseline": STANDALONE_BASELINE_SCHEMA,
    "telemetry_fixture": TELEMETRY_FIXTURE_SCHEMA,
    "topology": TOPOLOGY_SCHEMA,
    "tuning": TUNING_SCHEMA,
    "tuning_sweep_log": TUNING_SWEEP_LOG_SCHEMA,
}

# Explicit allowlist of non-receipt utility JSON files living under benchmarks/receipts/.
LEGACY_RECEIPT_ALLOWLIST: frozenset[str] = frozenset({"net_probe_v2_10gbe.json"})

# Historical benchmark receipt schemas recognized when reading git `--base-ref`
# snapshots for cross-version anti-restamp pairing (candidate receipts still
# strictly require BENCHMARK_SCHEMA).
HISTORICAL_BENCHMARK_SCHEMAS: frozenset[str] = frozenset({
    BENCHMARK_SCHEMA,
    "hybridafd.benchmark.v2",
})


def validate_eval_progress_event(event: dict) -> list[str]:
    """Return contract errors for a known event, without accepting extensions as data."""
    from packages.eval_contracts.progress import validate

    try:
        return [] if validate(event) else ["unknown evaluation event"]
    except ValueError as exc:
        return [str(exc)]
