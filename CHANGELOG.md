# Changelog

All notable changes to HybridAFD are documented in this file.

## [0.2.0] - 2026-12-07

### Official Qwen4-35B-A3B (`FP8-B128` & Lossless `BF16` + Single-Machine `--standalone` + Adaptive `DFlash2`)
- **First-Class Single-Machine `--standalone` Mode (`1× Mac` or `1× CUDA GPU`):** Added `--standalone` support across `./hybridafd plan`, `./hybridafd serve`, `./hybridafd monitor`, `scripts/build_mac.sh --target server` (`hybridafd-mac-server`), and release packaging — allowing `Qwen4-35B-A3B-FP8` (`>= 48 GiB` CUDA GPU or `>= 64 GB` Mac) and `BF16` (`>= 80 GiB` CUDA GPU or `>= 128 GB` Mac) to serve directly on one machine using the same binaries, zero-conversion official HF loader, and `./hybridafd monitor` TUI (`STANDALONE` mode with automatic `hw.memsize` macOS PLE offload selection).
- **CUDA Graphs, 188-SM Split-K Decode & Batched Tensor-Core Prefill (`coordinators/qwen4/qwen4_afd.cu`, `cuda_gpu.zig`):** Added CUDA Graph-captured decode + 188-SM Split-K FP8/BF16 GEMV + fused HC RMSNorm and cuBLASLt/Tensor-Core prefill — reaching **`180.5 tok/s` undrafted** (`252.4` MTP-1, **`350.1` Adaptive DFlash2 pooled / `485.0` JSON**, **`375.0` `C=8`**, **`18,506 tok/s`** 32K cold prefill, **`43 ms`** warm TTFT) standalone on `1× RTX PRO 6000`.
- **Metal 4 NAX Prefill & Swizzled Decode (`metal/`, `coordinators/qwen4/qwen4_metal_kernels.metal`):** Added shared Metal 4 NAX `BM=64` remote MoE prefill and WY-NAX GDN prefill — delivering **`10,243 tok/s`** BF16 / **`9,242 tok/s`** FP8 32K prefill on `512 GB M5 Ultra` (`142.4` BF16 / `174.4` FP8 Adaptive DFlash2, `191.8` C=8) and a **~2× cold prefill speedup** on `DeepSeek-V4.1-Flash` `685B` (`K=0`: `782 → 1,541 tok/s`; `K=10`: `1,461 → 2,630 tok/s`).
- **Official Bundled `MTP-1` Default + Opt-In Shared `Adaptive DFlash2` (`coordinators/common/adaptive_draft.zig`):** Bundled `mtp.layers.0` remains the out-of-the-box default; opt-in `--drafter <dir>` enables pinned third-party `RadixArk/Qwen4-35B-A3B-Dflash2` (verified by `./hybridafd download --model qwen4-35b-fp8 --role drafter --drafter dflash2` against pinned SHA-256) with fail-closed admission and `100%` SHA-256 bit-exact `Undrafted == MTP-1 == Adaptive DFlash2` parity across all `8` Qwen4 hybrid and standalone profiles.
- **Zero-Conversion Direct Official HF Loading, Host-RAM Prompt Cache & Async-NVMe `L2` PLE (`metal/qwen4_hf_loader.zig`):** Both Linux CUDA and Apple Silicon Metal 4 load unmodified `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8` checkpoints directly (`F_NOCACHE` positional `pread`, `0.00 MB` Δswap), store prefix snapshots in pinned Host RAM (`0.04–0.20 s` 32K warm TTFT, `cold == warm` bit-exact), and support `--ple-offload auto|nvme|rtx_ram` (`19.1 GiB` FP8 / `38.1 GiB` BF16).
- **12 Verified `v0.2.0` Hardware Profiles (`4` DeepSeek-V4.1-Flash + `4` Qwen4 Hybrid + `4` Qwen4 `--standalone`, `0.00 MB` Δswap, `100%` SHA-256 Exact):**
  - **DeepSeek-V4.1-Flash `685B` (`C=16` scaling restored across qualifying profiles):**
    - `2× RTX PRO 6000 + 2× 512 GB M5 Ultra` (`K=22`, `4× TB5 RDMA` EP=2): **`142.1`** `C=1` · **`284.1 tok/s`** `C=16` · `11,470 tok/s` 32K PF (`87 ms` warm)
    - `1× RTX PRO 6000 + sim-256 GB M5 Ultra` (`K=10`, `10GbE`): **`97.7`** `C=1` · **`197.3 tok/s`** `C=16` · `2,630 tok/s` 32K PF (`80 ms` warm)
    - `SIM 1× RTX 5090 (31.8 GiB) + 512 GB M5 Ultra` (`K=0`, `10GbE`): **`81.7`** `C=1` · **`202.9 tok/s`** `C=16` · `1,541 tok/s` 32K PF (`85 ms` warm)
    - `2× DGX Spark GB10 + 128 GB M5 Max` (`K=25`, `400G RoCEv2 + 2.5GbE`): **`37.1`** `C=1` · **`65.0 tok/s`** `C=8` · `2,080 tok/s` 32K PF (`268 ms` warm)
  - **Qwen4-35B-A3B Hybrid (`4` profiles):**
    - `1× RTX PRO 6000 + sim-96 GB M5 Ultra` (`10GbE`, BF16 `K=20`, **`2× 1M` ctx**, `30.2 GiB` Mac): `118.5` MTP-1 / **`156.4`** DFlash2 · **`186.0`** `C=2` DF2 · `4,040 tok/s` 32K PF (`174 ms` warm)
    - `SIM 1× RTX 5090 + sim-96 GB M5 Ultra` (`10GbE`, BF16 `K=10`, `45.2 GiB` Mac): `103.6` MTP-1 / **`128.1`** DFlash2 · **`165.8`** `C=4` MTP · `2,906 tok/s` 32K PF (`173 ms` warm)
    - `SIM 1× RTX 5090 + 128 GB M5 Max` (`2.5GbE`, FP8 `K=21`, `14.5 GiB` Mac): `95.7` MTP-1 / **`143.8`** DFlash2 (`+16.4%` vs solo) · **`148.7`** `C=8` DF2 (`+32%` vs solo) · `1,452 tok/s` 32K PF
    - `1× RTX PRO 6000 + 128 GB M5 Max` (`2.5GbE`, FP8 `K=20`, **`4× 648K`**, `15.2 GiB` Mac): `94.7` MTP-1 / **`147.0`** DFlash2 (`+19.0%` vs solo) · **`152.4`** `C=4` DF2 (`+51%` vs solo) · `1,407 tok/s` 32K PF
  - **Qwen4-35B-A3B Single-Machine `--standalone` (`4` baselines):**
    - `1× RTX PRO 6000` (FP8): `180.5` OFF / `252.4` MTP-1 / **`350.1`** DFlash2 (`485.0` JSON, **`375.0`** `C=8`, `18,506` 32K PF, `43 ms` warm)
    - `512 GB M5 Ultra` (FP8 / BF16): **`174.4`** / **`142.4`** DFlash2 (`191.8` / `170.7` `C=8`, `9,242` / `10,243` 32K PF, `97–99 ms` warm)
    - `128 GB M5 Max` (FP8, `nvme` PLE): `99.1` MTP-1 / **`123.6`** DFlash2 (`122.4` `C=4`, `4,613` 8K / `4,340` 32K PF, `44.7 GiB`)

### Thin Importable TensorFold Module, Horizon TUI & Build Hygiene
- **Thin Importable TensorFold Module (`build.zig`, `patches/0001-tensorfold-afd-core.patch`):** Shrunk upstream patches by **`-94.7%`** to a single `270`-line module-export patch while keeping all model coordinators and kernels cleanly owned in-tree under `coordinators/`, `metal/`, and `cuda/`.
- **Unified Horizon TUI (`cli/horizon_tui.py`, `cli/monitor_cmd.py`, `cli/plan_cmd.py`, `cli/tune_cmd.py`):** Added 4 switchable views (`layers`, `spectrum`, `quiet`, `delta` via `v`), live `--progress-jsonl` tuning telemetry, monotonic `LoadProgress` in `AFD_OP_WORKER_INFO`, `--view layers` default for `monitor` (`spectrum` for `plan`/`tune`), `--theme auto` with crisp `dark` unconfirmed fallback, and dynamic peak-`tok/s` hero selection for `docs/assets/monitor-hero.svg`.
- **Fingerprint-Neutral `VERSION` File & Chip-Scoped Kernel Fingerprints:** Decoupled native `--version` banners into root `VERSION` (`metal/common/version.zig` + `-DHYBRIDAFD_VERSION`) and split numerics vs. performance per-chip fingerprints (`tools/affected_benchmarks.py`) so version bumps never invalidate verified receipts.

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
