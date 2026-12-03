# Contributing to HybridAFD

> [!IMPORTANT]
> **Pre-1.0 Roadmap Notice (`v0.2.0` Kernel Refactor):** Bug reports, real-hardware benchmark receipts, CLI/Dashboard improvements, tests, and documentation PRs are welcome immediately. If you plan to add a **new Metal shader, CUDA kernel, or quantization family**, please open an issue first — a modular kernel recipe architecture (`metal/common/`, composable Family-1 decode skeleton) and the `hybridafd.tuning.v2` schema are landing in **`v0.2.0`**, so coordinating up front avoids rework against moving files.

HybridAFD uses a single shared pre-flight engine (`tools/preflight.py`) for both local verification and GitHub Actions CI. Contributions are organized into four clear lanes.

## The Four Contribution Lanes

| Lane | Scope | Required Checks |
|---|---|---|
| **1. `receipt`** | Real-hardware benchmark receipts & `SIM -> REAL` promotions | `bench/validate_receipts.py`, `rig.simulated == false` for real replacements, zero swap (`swap_mb == 0.0`), exact parity (`metrics.parity.status == "exact"`), `tools/preflight.py --lane receipt` |
| **2. `profile`** | New model or rig entries in `models/catalog.json` | All Lane 1 checks + strict `cli/catalog.py` validation + `./hybridafd plan --model deepseek-v41-flash --vram 96 --mac-ram 256 --json` dry-run |
| **3. `kernel`** | CUDA, Metal, or Zig kernel additions/optimizations *(open an issue first ahead of `v0.2.0`)* | All Lane 1 checks + `0-ULP` parity verification (`./hybridafd tune --quant mxfp4 --verify-only --json`) + `zig fmt --check` + `tools/affected_benchmarks.py` scope check |
| **4. `code`** | CLI, dashboard, planner, slicer, tests, or docs | Fast linting (`ruff`, `shellcheck`), privacy & `<= 2 MB` size scrub, host unit tests (`python3 -m unittest`), and `tools/preflight.py --lane code` |

---

<a id="replace-a-sim"></a>
## Replace a `SIM` Cell

Cells tagged **SIM** in `README.md` were measured on simulated VRAM caps (for example, an RTX PRO 6000 capped to 31.8 GiB to model an RTX 5090). If you have the real target hardware and your benchmark passes Gates 1–5 (`rig.simulated == false`, `0.00 MB` swap, zero reserve overflows, CUDA-exact parity):

```bash
# 1. Validate receipt schema, exact parity, and Gate 5 roofline bounds
python3 bench/validate_receipts.py benchmarks/receipts/<slug>.json

# 2. Run pre-flight privacy scrub & lane checks
python3 tools/preflight.py --lane receipt --files benchmarks/receipts/<slug>.json --json
```

---

## Quick Local Commands

```bash
# Verify zero-overhead Metal 4 parity or generate tuning/<chip>_<quant>.json (<= 512 MiB GPU footprint)
./hybridafd tune --quant mxfp4 --verify-only --json
./hybridafd tune --quant all --json

# Inspect per-kernel fingerprints and affected benchmarks for your diff (read-only)
python3 tools/affected_benchmarks.py --fingerprints --json
python3 tools/affected_benchmarks.py --base main --json

# Read-only mirror of CI (auto-detects lane from changed files)
python3 tools/preflight.py --json

# Explicit lane or file list
python3 tools/preflight.py --lane receipt --files benchmarks/receipts/<slug>.json --json
python3 tools/preflight.py --lane profile --json
python3 tools/preflight.py --lane kernel --files metal/afd_moe_worker.zig benchmarks/receipts/<slug>.json
python3 tools/preflight.py --lane code --strict-tools
```

---

## What CI Verifies Automatically

1. **Fast, low-noise linting (`pyproject.toml`):** `ruff check` (`E`, `F`, `W`, `B`, `UP`, ignoring `E501`), `shellcheck -S warning` on shell scripts, and `zig fmt --check` when `.zig` files change. Missing linters soft-skip locally with an install hint and are strictly enforced in CI (`--strict-tools`).
2. **Privacy & repo-size hygiene (blocking everywhere):** Rejects `/Users/<name>/`, `/home/<name>/`, private `/srv/` mount paths, RFC 1918 private IPv4 literals (RFC 5737 documentation examples like `192.0.2.10` and `127.0.0.1` are allowed), `.lan`/`.local` hostnames, common API tokens (`ghp_`, `github_pat_`, `hf_`, `sk-`, `AKIA`), and any single tracked file `> 2 MB`.
3. **Anti-tamper, autotuning contract & performance gates:** Strict `hybridafd.benchmark.v2` schema validation, Gate 5 empirical roofline verification, CUDA-exact parity (no silent relaxed-math regressions), kernel autotuning architectural contract (`tests/test_kernel_tuning_contract.py` — every Metal shader declares `[[function_constant(N)]]` or `// hybridafd:no-autotune (<reason>)`, every Metal serving worker uses `tuning_loader.zig`, and every autotuned CUDA kernel dispatches via `cuda/tuning_table.cuh`), and `ci-gate` status aggregation across path-filtered macOS / CUDA builds.
4. **Sticky PR receipt diff:** PRs touching `benchmarks/receipts/**` or `models/catalog.json` receive a structured comparison summary (`C=1`, `C*`, memory deltas, `SIM -> REAL` badge, and Gate 1–5 status).
