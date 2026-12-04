# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for HybridAFD persisted JSON artifact schemas.

Every persisted public JSON artifact carries one uniform top-level envelope key:
    "schema": "hybridafd.<domain>.v1"

All parsers and validators fail closed on missing or unknown schema identifiers.
"""
from __future__ import annotations

ASSETS_MANIFEST_SCHEMA = "hybridafd.assets_manifest.v1"
BASELINES_SCHEMA = "hybridafd.baselines.v1"
BENCH_RUN_SCHEMA = "hybridafd.bench_run.v1"
BENCHMARK_SCHEMA = "hybridafd.benchmark.v1"
CATALOG_SCHEMA = "hybridafd.catalog.v1"
CLI_SCHEMA = "hybridafd.cli.v1"
KERNEL_SEARCH_SCHEMA = "hybridafd.kernel_search.v1"
PROFILE_PACK_SCHEMA = "hybridafd.profile_pack.v1"
PROMPTS_SCHEMA = "hybridafd.prompts.v1"
TELEMETRY_FIXTURE_SCHEMA = "hybridafd.telemetry_fixture.v1"
TOPOLOGY_SCHEMA = "hybridafd.topology.v1"
TUNING_SCHEMA = "hybridafd.tuning.v1"

ALL_SCHEMAS: dict[str, str] = {
    "assets_manifest": ASSETS_MANIFEST_SCHEMA,
    "baselines": BASELINES_SCHEMA,
    "bench_run": BENCH_RUN_SCHEMA,
    "benchmark": BENCHMARK_SCHEMA,
    "catalog": CATALOG_SCHEMA,
    "cli": CLI_SCHEMA,
    "kernel_search": KERNEL_SEARCH_SCHEMA,
    "profile_pack": PROFILE_PACK_SCHEMA,
    "prompts": PROMPTS_SCHEMA,
    "telemetry_fixture": TELEMETRY_FIXTURE_SCHEMA,
    "topology": TOPOLOGY_SCHEMA,
    "tuning": TUNING_SCHEMA,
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
