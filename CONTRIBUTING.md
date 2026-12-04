# Contributing to HybridAFD

> **Pre-1.0 note:** HybridAFD is pre-1.0 and CUDA/Metal kernels and engine internals are actively evolving. Please open an issue to discuss before starting kernel work so we can coordinate cleanly.

Bug reports, documentation or CLI fixes, and real-hardware benchmark receipts (especially `SIM -> REAL` promotions on real RTX 5090, RTX PRO 6000, DGX Spark, or Apple Silicon rigs) are very welcome.

## Pull Request Structure (Small, Composable Stacked PRs)

Prefer small, single-concern PRs that stack cleanly in architectural order rather than monolithic multi-layer diffs:

1. **Wire & Protocol (`proto/`):** Header/contract changes and protocol safety tests first.
2. **Kernels, Workers & Parity Proof (`metal/`, `cuda/`, `tuning/`, affected receipts):** Quant codecs, kernel changes, and autotuning tables isolated per family — **must include exact-parity verification (`./hybridafd tune --quant <family> --verify-only` / `tune_metal --mode bench-parity-cost`) and updated certified receipt(s)** before acceptance so numerical parity and roofline floors are verified before landing.
3. **Coordinator & Runtime (`coordinators/`, `scripts/`, `docker/`):** Engine wiring, scheduling, and build/packaging updates stacked on the verified kernel layer.
4. **CLI, Monitor & Tooling (`cli/`, `bench/`, `tools/`, `tests/`):** User-facing subcommands, telemetry, and test coverage.
5. **Additional Hardware Receipts & Docs (`benchmarks/receipts/`, `docs/`, `README.md`):** New rig profiles (`SIM -> REAL` promotions), generated cards, and documentation updates on top.

Each PR in a stack should build and pass `python3 tools/preflight.py` independently, target a clear base branch, and keep one logical change per PR.

## Quick Local Checks

Before opening a pull request, run the local pre-flight verifier (mirrors CI: linting, privacy/size scrub, schema registry, and unit tests):

```bash
# Run local pre-flight checks
python3 tools/preflight.py

# Validate a benchmark receipt (schema, empirical roofline, zero swap, exact parity)
python3 bench/validate_receipts.py benchmarks/receipts/<slug>.json
```

## Replacing a `SIM` Cell

Cells tagged **SIM** in [`README.md`](README.md) were measured under simulated VRAM caps. If you have the real target hardware and your run passes `bench/validate_receipts.py` (`rig.simulated == false`, `0.00 MB` Mac swap, exact parity), open a PR adding your receipt under `benchmarks/receipts/`.

## Versioning & Contracts

See [`docs/VERSIONING.md`](docs/VERSIONING.md) for SemVer policy, `"schema": "hybridafd.<domain>.v1"` envelopes, `AFD_PROTO_VERSION = 1`, and kernel naming conventions.
