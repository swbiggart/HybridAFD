# Contributing to HybridAFD

> **Pre-1.0 note:** HybridAFD is pre-1.0 and CUDA/Metal kernels and engine internals are actively evolving. Please open an issue to discuss before starting kernel work so we can coordinate cleanly.

Bug reports, documentation or CLI fixes, and focused engineering PRs are very welcome.

## Pull Request Structure (Small, Composable Stacked PRs)

Prefer small, single-concern PRs that stack cleanly in architectural order rather than monolithic multi-layer diffs:

1. **Wire & Protocol (`proto/`):** Header/contract changes and protocol safety tests first.
2. **Kernels, Workers & Parity Proof (`metal/`, `cuda/`, `tuning/`):** Quant codecs, kernel changes, and autotuning tables isolated per family — **must include exact-parity verification (`./hybridafd tune --quant <family> --verify-only` / `tune_metal --mode bench-parity-cost`)** so numerical parity is verified before maintainer-coordinated receipt re-verification.
3. **Coordinator & Runtime (`coordinators/`, `scripts/`, `docker/`):** Engine wiring, scheduling, and build/packaging updates stacked on the verified kernel layer.
4. **CLI, Monitor & Tooling (`cli/`, `bench/`, `tools/`, `tests/`):** User-facing subcommands, telemetry, and test coverage.
5. **Maintainer Receipts & Docs (`benchmarks/receipts/`, `docs/`, `README.md`):** Verified hardware profiles, generated cards, and documentation updates on top.

Each PR in a stack should build and pass `python3 tools/preflight.py` independently, target a clear base branch, and keep one logical change per PR.

## Quick Local Checks

Before opening a pull request, run the local pre-flight verifier (mirrors CI: linting, privacy/size scrub, schema registry, and unit tests):

```bash
# Run local pre-flight checks
python3 tools/preflight.py

# Validate a benchmark receipt (schema, empirical roofline, zero swap, exact parity)
python3 bench/validate_receipts.py benchmarks/receipts/<slug>.json
```

## Hardware Results & Benchmark Receipts

Committed files under `benchmarks/receipts/` are intentionally kept to a small, maintainer-verified set of reproducible hardware profiles so every kernel or runtime change can be re-verified end-to-end without stale receipts accumulating.

- Please **do not** open unsolicited PRs adding new hardware receipts or replacing `SIM` cells.
- If you run HybridAFD on native hardware and want to share measurements, report a discrepancy against a `SIM` profile, or offer a tuning table for an uncovered Apple Silicon / CUDA chip, **open a GitHub Issue first** so we can coordinate cleanly.

## Versioning & Contracts

See [`docs/VERSIONING.md`](docs/VERSIONING.md) for SemVer policy, `"schema": "hybridafd.<domain>.v1"` envelopes, `AFD_PROTO_VERSION = 1`, and kernel naming conventions.
