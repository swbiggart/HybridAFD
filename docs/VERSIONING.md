# Versioning, Schemas & Compatibility (`v0.2.1`)

This document defines HybridAFD's public versioning guarantees, JSON schema lifecycle, binary wire protocol contract, environment variable surface, kernel naming conventions, and native binary `--version` reporting.

---

## 1. Semantic Versioning & `0.x` Stability Promise

HybridAFD follows [Semantic Versioning 2.0.0](https://semver.org/):

- **Public `v0.1.0+` Baseline:** Every public contract — CLI commands (`./hybridafd --help-json`), JSON artifact envelopes, AFD TCP wire framing, and `/afd_stats` telemetry — starts cleanly at **`v1` / `0.1.0`** and remains backward-compatible in **`v0.2.1`**.
- **Within `0.x.y` (patch releases):** Bug fixes, tuning-table updates, new hardware profiles/receipts, and backward-compatible model additions will not break existing `v1` schemas, CLI flags, or `AFD_PROTO_VERSION = 1` wire compatibility.
- **Minor bumps (`0.x.0`):** Breaking changes to public schemas or wire framing are accompanied by an explicit schema version bump (`v1` → `v2`) or protocol version bump (`AFD_PROTO_VERSION`), release notes in [`CHANGELOG.md`](../CHANGELOG.md), and fail-closed version checks.
- **Version Single Source of Truth:** Root `VERSION` (`metal/common/version.zig` + `-DHYBRIDAFD_VERSION`), `pyproject.toml`, `cli/__init__.py`, `models/catalog.json`, and `CHANGELOG.md` are verified by CI (`release_version_consistency`) to carry the exact same release version string without invalidating kernel fingerprints on version bumps.

---

## 2. The Split Rule (Versioning vs. Code Naming)

HybridAFD strictly separates **external wire/artifact versioning** from **source-code naming**:

1. **Versioned (external contracts):** JSON `"schema"` IDs (`hybridafd.<domain>.v1`), TCP wire protocol (`AFD_PROTO_VERSION = 1`), HTTP telemetry (`stats_schema = 1`), and Git release tags (`v0.1.0`).
2. **Unversioned (source code & kernel symbols):** Source files, kernel namespaces (`namespace sm120`), `__global__` CUDA kernels, `kernel void` Metal functions, `dispatch_*`/`launch_*` helpers, and autotuning op keys use descriptive **architectural names** (for example, `cuda/kernels_sm120_tc.cuh`, `fp8_decode_tc`, `fp4_decode`, `metal/common/tuning.zig`) rather than sequential `_v2`/`_v3` suffixes.
3. **Historical Receipt & Card Archive Filename Carve-Out:** Committed benchmark receipt filenames under `benchmarks/receipts/*.json`, generated card asset paths under `docs/assets/cards/**`, and receipt `"id"` strings are treated as immutable historical archive identifiers and are never renamed retroactively so anti-restamp diff tooling (`tools/pr_receipt_diff.py`) can pair refreshed receipts against their prior baselines by path and ID.

---

## 3. Uniform `"schema": "hybridafd.<domain>.v1"` Envelope

Every machine-readable JSON document produced or consumed by HybridAFD carries a top-level `"schema"` string registered in the single source of truth [`cli/schemas.py`](../cli/schemas.py):

| Domain | Canonical Schema ID | Primary Artifact / Endpoint |
|---|---|---|
| Model catalog | `hybridafd.catalog.v1` | `models/catalog.json` |
| Autotuning table | `hybridafd.tuning.v1` | `tuning/*.json` (Metal & CUDA) |
| Benchmark receipt | `hybridafd.benchmark.v1` | `benchmarks/receipts/*.json` |
| Live benchmark run | `hybridafd.bench_run.v1` | `bench/run_bench.py --out` |
| Prompt suite | `hybridafd.prompts.v1` | `bench/prompts.json` |
| CLI introspection | `hybridafd.cli.v1` | `./hybridafd --help-json` |
| Cluster topology | `hybridafd.topology.v1` | Embedded in benchmark receipts |

Parsers in Python, Zig (`metal/common/tuning.zig`), C++ (`metal/tune_metal.mm`), and CUDA (`cuda/tuning_table.cuh`) **fail closed** when `"schema"` is missing or does not match the exact expected `.v1` string.

---

## 4. Wire Protocol & Telemetry Handshake (`AFD_PROTO_VERSION = 1`)

- **AFD TCP Wire (`proto/afd_protocol.h` & `metal/common/wire.zig`):** `AFD_PROTO_VERSION = 1`.
- **Fail-Closed Handshake:** Both the Linux CUDA coordinator (`cuda/afd_client.h` Rank 0 & Rank 1), `./hybridafd serve`, and `./hybridafd monitor` verify `wire_version == AFD_PROTO_VERSION` during `AFD_OP_HELLO` and `AFD_OP_MODEL_INFO` before dispatching any inference or health frame. A version mismatch aborts immediately with a clear diagnostic rather than decoding incompatible payloads.
- **Coordinator Telemetry (`/afd_stats`):** Reports `"stats_schema": 1` on `127.0.0.1:28131` by default (or `api_port + 1` when `--port` is customized; binds `0.0.0.0:<stats_port>` with mandatory Bearer `HYBRIDAFD_API_KEY` auth only when `AFD_STATS_BIND_LAN=1` is exported for a non-loopback coordinator host). `./hybridafd monitor` detects DeepSeek step timers by key presence and degrades cleanly to RPC-only telemetry for thin-schema coordinators.

---

## 5. Environment Variable Surface (`HYBRIDAFD_*` + Engine `AFD_*` Carve-Out)

### User-Facing CLI & Security Environment Variables (`HYBRIDAFD_*`)
- `HYBRIDAFD_API_KEY`: Bearer authentication key for non-loopback `./hybridafd serve` (`:28130` / `:28131`) and outbound `./hybridafd monitor` requests.
- `HYBRIDAFD_TOKEN`: Shared secret for Mac Metal worker `AFD_OP_HELLO` authentication, `./hybridafd monitor --worker`, and multi-host `TP=2` control channel authentication.
- `HYBRIDAFD_ALLOW_UNAUTHENTICATED_LAN=1`: Explicit opt-in override permitting unauthenticated non-loopback HTTP binds (matches `--unsafe-no-auth`).

### Internal Engine & Docker Runtime Environment Variables (`AFD_*` Carve-Out)
The native CUDA coordinator, `hybridafd-dsv41-rank1`, and `docker/docker-compose.yml` consume low-level `AFD_*` runtime variables injected by `./hybridafd serve` or Docker Compose:
- `AFD_PEER_HOST`, `AFD_PEER_PORT`, `AFD_PEER1_HOST`, `AFD_PEER1_PORT`, `AFD_STATS_PORT`, `AFD_STATS_BIND_LAN`, `AFD_LINK_TOPOLOGY`, `AFD_NIC0_IFACE`, `AFD_NIC0_SRC_IP`, `AFD_NIC1_IFACE`, `AFD_NIC1_SRC_IP`, `AFD_LOCAL_LAYERS`, `AFD_CKPT_DIR`, `AFD_TP_SIZE`, `AFD_TP_RANK`, `AFD_TP_MASTER`, `AFD_TP_PORT`, `AFD_TP_TOKEN`, `AFD_TOKEN`, `AFD_FP8_WIRE`, `AFD_USE_DSPARK`, `AFD_DSPARK_BLOCK`, `AFD_MAX_SLOTS`, `AFD_MAX_CONTEXT`, `AFD_PREFIX_CACHE_GIB`, `AFD_MTU`.

User-facing `./hybridafd` CLI flags and documentation standardize on `HYBRIDAFD_*`; `AFD_*` remains the documented internal engine/container runtime interface.

---

## 6. Native Binary `--version` Reporting

All in-tree native binaries accept `--version` (and `-V`) and print a deterministic single-line version banner without initializing GPUs or opening sockets:

| Binary | Output Format |
|---|---|
| `hybridafd-mac-worker` | `hybridafd-mac-worker 0.2.1 (proto=v1, target=darwin-arm64)` |
| `hybridafd-mac-server` | `hybridafd-mac-server 0.2.1 (proto=v1, target=darwin-arm64)` |
| `hybridafd-tune-metal` | `hybridafd-tune-metal 0.2.1 (proto=v1, target=darwin-arm64)` |
| `hybridafd-dsv41-rank1` | `hybridafd-dsv41-rank1 0.2.1 (proto=v1, target=linux-x86_64\|linux-aarch64)` |
| `hybridafd-dsv41-server` / `hybridafd-server` | Upstream TensorFold engine (`tensorfold-native <ver>`) |
