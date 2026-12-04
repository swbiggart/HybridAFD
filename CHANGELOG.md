# Changelog

All notable changes to HybridAFD are documented in this file.

## [Unreleased]

## [0.1.0] - 2026-12-04

Initial public release of **HybridAFD** — Attention-FFN Disaggregation across NVIDIA Blackwell GPUs and Apple Silicon over standard TCP/IP.

### Launch Model & Verified Hardware Profiles
- **DeepSeek-V4.1-Flash (`685B` / `37B` Active, `MXFP4` + Adaptive DSpark-7):** `13` Roofline-verified receipt-backed hardware profiles across `2× RTX PRO 6000`, `1× RTX PRO 6000`, `SIM 1× RTX 5090` (`31.8 GiB` VRAM cap), and `2× DGX Spark GB10` (`243.4 GiB` usable), paired with `96 GB`–`512 GB` Apple Silicon Macs (`1`-Mac 10GbE/2.5GbE, `2`-Mac Dual 10GbE Striped, `2`-Mac `4× TB5 RDMA` auto-GID EP=2, and `2`-Mac TB5 Plain TCP EP=2) at `0.00 MB` Mac swap.
- **Exact Parity Scope:** All `13/13` profiles re-certified from the staged `v0.1.0` public export tree (`kernel_fingerprint=2235597dde2b5d88`, Mac & CUDA autotuning tables loaded) and verified SHA-256 bit-exact comparing Adaptive DSpark-7 against undrafted decode on the same HybridAFD engine and `K` split (`8/8` incl. `512`-token copy-rewrite on all `13/13` profiles), plus `8K` identical-prompt `cold == warm` prefix cache bit-exact parity on all `13/13` profiles and `126K` (`128K` tier) cold/warm prefill & cache-hit verification.
- **Async-NVMe Engram Offload:** Streams `188.8 GiB` of `L1 + L14` Engram tables via 24-thread asynchronous NVMe `pread` (`~1.0–1.7 GiB` C=1 / `2.1–4.8 GiB` peak on RTX workstations, `~6.8 GiB` on DGX Spark; `~0.6%–1.2%` `C=1` decode overhead), with automatic host-RAM pinning (`rtx_ram`) on `>= 220 GiB` hosts.

### Architecture, Build, CI & Wire Protocol
- **Single-Source-of-Truth Build:** Pins `third_party/tensorfold` to upstream `ashhart/TensorFold` (`v1.3.8`, `fb00ac31e`, verified via `third_party/TENSORFOLD_PIN`) with a surgical hook patch (`patches/0001-tensorfold-afd-core.patch`) and in-tree CUDA/Metal engines (`cuda/`, `metal/`, `coordinators/deepseek_v41/`).
- **Multi-Arch CUDA, Prebuilt Releases & GHCR Image:** Portable native builds (`--cpu apple_m1` in `scripts/build_mac.sh`, `--cpu baseline` in `scripts/build_cuda.sh`, `HYBRIDAFD_RELEASE_BUILD=1`), checksum-verified GitHub Release tarballs (`scripts/build_release.sh`, `scripts/fetch_binaries.py`), SLSA Build Provenance Attestations, path-filtered PR CI (`.github/workflows/ci.yml`), and prebuilt multi-arch GHCR container image `ghcr.io/swbiggart/hybridafd:0.1.0` (`linux/amd64` RTX `sm_120a` + `linux/arm64` DGX Spark `sm_121a`, Zig `0.17.0` + CUDA `13.3.1`).
- **Lossless BF16 TCP Wire:** Single protocol header (`proto/afd_protocol.h`) carrying raw lossless BF16 activations over persistent `TCP_NODELAY` sockets for both decode and prefill.

### Zero-SSH Per-Machine CLI & `./hybridafd monitor` TUI
- Six explicit per-machine subcommands (`plan`, `download`, `worker`, `serve`, `tune`, `monitor`) with zero SSH invocations and declarative catalog planning (`models/catalog.json`).
- Live TCP handshake verification (`AFD_OP_HELLO` + `AFD_OP_MODEL_INFO` + `AFD_OP_PING` RTT) and `--strict` warning escalation in `./hybridafd serve`.
- Dedicated `0x0AFD` port block (`cli/ports.py`: `:28130` HTTP API + auto-derived `:28131` `/afd_stats` sidecar, keeping `:29950` / `:29960` / `:29970` AFD wire ports unchanged).
- Built-in SSH-native **Overlap Waterfall** terminal monitor (`./hybridafd monitor`, zero listening ports, interactive `--replay <receipt.json>` cycling real receipt phases, pure-SVG hero renderer `docs/assets/monitor-hero.svg`, shared `cli/palette.py` hardware-semantic palette): one-column-per-layer placement with green CUDA / violet Metal rank plies around the wire, a to-scale `serial` vs `actual` step ledger, 3-row block `tok/s`, live OSC 11 auto-theme with adaptive `SGR 39` fallback (`tmux`/`screen`/SSH), WCAG-checked dark/light/adaptive palettes, `NO_COLOR` Metal stripes, `--ply-mode auto|solid|rows` (auto-rows on Terminal.app, live `r` toggle), live `t` theme toggle, `< 72×16` resize guard, and rig-aware macOS swap provenance (`--local-swap-guard auto|on|off`).

### Security & Licensing
- Loopback-by-default HTTP API (`127.0.0.1:28130`) with mandatory `--api-key` / `HYBRIDAFD_API_KEY` on non-loopback binds (protecting `/afd_stats`, `/afd_reset_stats`, and `/afd_config` on `:28131`).
- Mandatory `AFD_OP_HELLO` shared-secret token authentication, environment-only secret passing to child processes, connection caps, socket timeouts, optional `--allow-peer <ip>` IP filtering, and ReleaseFast bounded wire/decompression checks (`metal/wire_safety.zig`).
- Apache-2.0 `LICENSE`, `NOTICE` (upstream TensorFold attribution), `THIRD_PARTY_NOTICES.md`, `SECURITY.md`, and `CHANGELOG.md`.
