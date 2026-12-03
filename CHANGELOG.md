# Changelog

All notable changes to HybridAFD are documented in this file.

## [Unreleased]

### CI, Release Automation & Build Portability
- **Hardened Path-Filtered PR CI (`.github/workflows/ci.yml`):** Pinned all GitHub Actions to full 40-character commit SHAs with `persist-credentials: false` and least-privilege `contents: read`, added always-on `preflight-hygiene` (`tools/preflight.py`), path-filtered `macos-26` (`--cpu apple_m1`) and CUDA `13.3.1` `sm_120a` (`--cpu baseline`) build jobs with packaging hygiene checks, and a single required `ci-gate` aggregator job for GitHub Rulesets.
- **Unified Multi-Platform Release Pipeline (`.github/workflows/release.yml`):** Replaced standalone `docker-publish.yml` with tag-driven SemVer/changelog/preflight validation, parallel 3-platform portable tarball builds (`darwin-arm64`, `linux-x86_64-sm120`, `linux-aarch64-sm121`), hermetic multi-arch GHCR Docker builds holding `:latest` until publish, `SHA256SUMS.txt` + SLSA Build Provenance Attestations on Draft Releases, and monotonic `:latest` promotion + live `scripts/fetch_binaries.py` verification on `release: [published]` in the protected `release` environment.
- **Portable CPU Build Targets:** Added `--cpu` flag and `HYBRIDAFD_RELEASE_BUILD=1` portable defaults (`apple_m1` in `scripts/build_mac.sh`, `baseline` in `scripts/build_cuda.sh`, wired through `scripts/bootstrap.sh`, `scripts/build_release.sh`, and `docker/Dockerfile`).

## [0.1.0] - 2026-12-02

Initial public release of **HybridAFD** — Attention-FFN Disaggregation across NVIDIA Blackwell GPUs and Apple Silicon over standard TCP/IP.

### Launch Model & Verified Hardware Profiles
- **DeepSeek-V4.1-Flash (`685B` / `37B` Active, `MXFP4` + Adaptive DSpark-7):** `13` Gate 5 receipt-backed hardware profiles across `2× RTX PRO 6000`, `1× RTX PRO 6000`, `SIM 1× RTX 5090` (`31.8 GiB` VRAM cap), and `2× DGX Spark GB10` (`243.4 GiB` usable), paired with `96 GB`–`512 GB` Apple Silicon Macs (`1`-Mac 10GbE/2.5GbE, `2`-Mac Dual 10GbE Striped, `2`-Mac `4× TB5 RDMA` auto-GID EP=2, and `2`-Mac TB5 Plain TCP EP=2) at `0.00 MB` Mac swap.
- **Exact Parity Scope:** All `13/13` profiles verified SHA-256 bit-exact comparing Adaptive DSpark-7 against undrafted decode on the same HybridAFD engine and `K` split (`8/8` incl. `512`-token copy-rewrite on the `9` RTX profiles; `7/7` `C=1` prompts + `512`-token copy-rewrite on the `4` DGX Spark profiles), plus `cold == warm` prefix cache parity on `10/13` profiles and `partial-LCP` prefix cache parity on `2/13` profiles.
- **Async-NVMe Engram Offload:** Streams `188.8 GiB` of `L1 + L14` Engram tables via 24-thread asynchronous NVMe `pread` (`~1.0–1.7 GiB` C=1 / `4.6–5.3 GiB` peak after `80K` prefill on RTX workstations, `~4.0 GiB` on DGX Spark; `0.1%–1.2%` `C=1` decode overhead), with automatic host-RAM pinning (`rtx_ram`) on `>= 220 GiB` hosts.

### Architecture, Build & Wire Protocol
- **Single-Source-of-Truth Build:** Pins `third_party/tensorfold` to upstream `ashhart/TensorFold` (`95ae40817`) with a surgical hook patch (`patches/0001-tensorfold-afd-hooks.patch`) and in-tree CUDA/Metal engines (`cuda/`, `metal/`, `coordinators/deepseek_v41/`).
- **Multi-Arch CUDA, Prebuilt Releases & GHCR Image:** Native builds (`scripts/build_mac.sh`, `scripts/build_cuda.sh`), checksum-verified GitHub Release tarballs (`scripts/build_release.sh`, `scripts/fetch_binaries.py`), and prebuilt multi-arch GHCR container image `ghcr.io/swbiggart/hybridafd:0.1.0` (`linux/amd64` RTX `sm_120a` + `linux/arm64` DGX Spark `sm_121a`, Zig `0.17.0` + CUDA `13.3.1`).
- **Lossless BF16 TCP Wire:** Single protocol header (`proto/afd_protocol.h`) carrying raw lossless BF16 activations over persistent `TCP_NODELAY` sockets for both decode and prefill.

### Zero-SSH Per-Machine CLI & HybridAFD Dashboard
- Six explicit per-machine subcommands (`plan`, `download`, `worker`, `serve`, `tune`, `dashboard`) with zero SSH invocations and declarative catalog planning (`models/catalog.json`).
- Live TCP handshake verification (`AFD_OP_HELLO` + `AFD_OP_MODEL_INFO` + `AFD_OP_PING` RTT) and `--strict` warning escalation in `./hybridafd serve`.
- Built-in **HybridAFD Dashboard** (`./hybridafd dashboard`) with a real-time **Live Console** (animated AFD Fabric & CED Cone canvas, Step Anatomy waterfall, Wire RTT / Metal GPU oscilloscope, residency/overflow guards) and **Benchmarks Explorer** (receipt comparator and pure-SVG summary card renderer).

### Security & Licensing
- Loopback-by-default HTTP API (`127.0.0.1:8090`) with mandatory `--api-key` / `HYBRIDAFD_API_KEY` on non-loopback binds (protecting `/afd_stats`, `/afd_reset_stats`, and `/afd_config`).
- Mandatory `AFD_OP_HELLO` shared-secret token authentication, environment-only secret passing to child processes, connection caps, socket timeouts, optional `--allow-peer <ip>` IP filtering, and ReleaseFast bounded wire/decompression checks (`metal/wire_safety.zig`).
- Apache-2.0 `LICENSE`, `NOTICE` (upstream TensorFold attribution), `THIRD_PARTY_NOTICES.md`, `SECURITY.md`, and `CHANGELOG.md`.
