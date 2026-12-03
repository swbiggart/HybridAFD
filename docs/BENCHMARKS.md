# HybridAFD Benchmarks & Receipts (`v0.1.0`)

HybridAFD `v0.1.0` ships with **[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md) (`685B` total / `37B` active, MXFP4 + Adaptive DSpark-7)** across **13 exact-parity hardware profiles**. Every throughput figure in [`README.md`](../README.md), [`docs/models/deepseek-v41-flash.md`](models/deepseek-v41-flash.md), and `./hybridafd plan --list-presets` is backed 1-to-1 by a **Gate 5** JSON receipt in `benchmarks/receipts/` (empirical DRAM/wire/DVFS roofline + concurrency scaling + warm-prefix cache bounds validated by [`bench/validate_receipts.py`](../bench/validate_receipts.py)). Configurations without an exact committed receipt are reported as `unmeasured` by `./hybridafd plan`.

*More models and hardware profiles are planned for fast-follow `v0.1.x` releases.*

## 1. Uncapped Hardware Receipts (`4` Profiles)

Both the NVIDIA Blackwell GPU host(s) and Apple Silicon Mac(s) ran at native, uncapped memory capacity (`0.00 MB` Mac swap, lossless BF16 TCP wire, exact parity vs. undrafted decode on the same engine and `K` split):

| Rig & Interconnect | Split (`K` Local / Remote) | Engram Mode (Host RSS) | `C=1` Pooled | `C=2 / 4 / 8` (Peak) | `8K` / `32K` / `80K` True-Cold Prefill (`8K` Warm TTFT) | Receipt |
|---|---:|---|---:|---:|---:|---|
| 2× RTX PRO 6000 (`192 GiB`) + 2× 512 GB M5 Ultra *(10GbE + 4× TB5 RDMA EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | RTX RAM (`194.3 GiB`) | **135.0 tok/s** | 149.5 / 165.8 / 198.7 (**253.1** @ C=16) | 4,945 / 9,727 / **11,882** @ 80K (`0.14s`) | [`workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 2× 512 GB M5 Ultra *(Dual 10GbE Striped, zero TB5, EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | RTX RAM (`192.5 GiB`) | **131.8 tok/s** | 171.3 / 187.7 / 204.5 (**268.5** @ C=16) | 4,928 / 10,023 / **12,081** @ 80K (`0.14s`) | [`workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 1× 512 GB M5 Ultra *(10GbE, `138.2 GiB` Mac)* | `K=20` (`20 / 20`) | RTX RAM (`194.2 GiB`) | **126.0 tok/s** | 158.1 / 189.6 / 180.7 (**227.8** @ C=16) | 4,710 / 9,524 / **11,522** @ 80K (`0.14s`) | [`workstation_deepseek_v41_flash_1mac_dspark7.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_1mac_dspark7.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable / `256 GB` nominal, 400G RoCEv2) + Real 128 GB M5 Max *(2.5GbE, `101.4 GiB` Mac)* | `K=25` (`25 / 15`) | **Async-NVMe (`3.96 GiB`)** | **37.2 tok/s** | 53.1 / 53.1 / **63.6** | 1,721 / **2,272 tok/s** (`0.03s`) | [`workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json) |

## 2. Enforced Capacity-Cap Receipts (`9` Profiles)

Every run below enforced a hard memory/VRAM cap in the worker or coordinator on either the Apple Silicon Mac (`96 GB` / `78.0 GiB` wired cap or `256 GB` / `215.0 GiB` wired cap on `512 GB M5 Ultra` hardware sharing the identical `1,228 GB/s` unified memory bus, with `0.00 MB` swap and `0` overflows) or the GPU (`31.8 GiB` VRAM cap on Blackwell GB202 `RTX PRO 6000`, labeled **`SIM 1× RTX 5090`**). For `1× RTX PRO 6000` `K=10`, the Mac worker loaded only the active `L10..39` slice (`207.2 GiB <= 215.0 GiB` cap). Exact cap metadata is recorded in each JSON receipt. All `2× DGX Spark GB10` runs reflect `243.4 GiB` usable combined unified memory (`256 GB` nominal).

| Rig (With Explicit Cap Disclosure) | Split (`K` Local / Remote) | Engram Mode (Host RSS) | `C=1` Pooled | `C=2 / 4 / 8` (Peak) | `8K` / `32K` / `80K` True-Cold Prefill (`8K` Warm TTFT) | Receipt |
|---|---:|---|---:|---:|---:|---|
| 2× RTX PRO 6000 (`192 GiB`) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, 10GbE + 4× TB5 RDMA auto-GID EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.7` C=1 / `5.3 GiB` peak)** | **134.5 tok/s** | 152.2 / 185.5 / 198.5 (**250.1** @ C=16) | 4,886 / 9,497 / **11,558** @ 80K (`0.15s`) | [`workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, Dual 10GbE Striped, zero TB5, EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.8` C=1 / `5.5 GiB` peak)** | **130.0 tok/s** | 171.4 / 200.2 / 208.8 (**252.4** @ C=16) | 5,328 / 9,886 / **11,837** @ 80K (`0.14s`) | [`workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 1× 256+ GB M5 Ultra *(`215 GiB` cap, 10GbE, `138.2 GiB` Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.6` C=1 / `2.4 GiB` peak)** | **124.9 tok/s** | 162.6 / 182.4 / 184.4 (**221.1** @ C=16) | 4,629 / 9,345 / **11,418** @ 80K (`0.15s`) | [`workstation_deepseek_v41_flash_nvme_engram.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_nvme_engram.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, 10GbE + TB5 Plain TCP `--ep-transport tcp`, zero `rdma_ctl`, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.8` C=1 / `5.4 GiB` peak)** | **124.1 tok/s** | 184.7 / 182.9 / 200.4 (**254.0** @ C=16) | 4,932 / 9,558 / **11,562** @ 80K (`0.14s`) | [`workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json) |
| 1× RTX PRO 6000 (`96 GiB`, TP=1) + 1× 256+ GB M5 Ultra *(`215 GiB` cap, 10GbE, `L10..39` sliced, `207.2 GiB` Mac)* | `K=10` (`10 / 30`) | **Async-NVMe (`0.9` C=1 / `1.4 GiB` peak)** | **94.7 tok/s** | 120.4 / 147.3 / **148.0** | 1,295 / 1,472 / **1,515** @ 80K (`0.15s`) | [`workstation_deepseek_v41_flash_1x6000_tp1.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` CAP, `22.14 GiB` peak VRAM, TP=1) + 1× 512 GB M5 Ultra *(10GbE, `276.2 GiB` Mac)* | `K=0` (`0 / 40`) | **Async-NVMe (`1.35 GiB`)** | **85.4 tok/s** | 109.1 / 130.2 / **131.9** | 759 / **825 tok/s** (`0.16s`) | [`sim5090_deepseek_v41_flash_tp1.json`](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable) + 1× 256+ GB M5 Ultra *(`215 GiB` cap, 2.5GbE, `138.2 GiB` Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`3.96 GiB`)** | **40.7 tok/s** | 60.1 / 57.4 / **66.4** | 663 / **2,803 tok/s** (`0.02s`) | [`workstation_2spark_256g_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_256g_deepseek_v41_flash_v2.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, 4× TB5 RDMA EP=2, `67.9 GiB`/Mac, 2.5GbE)* | `K=20` (`20 / 20`) | **Async-NVMe (`3.96 GiB`)** | **39.8 tok/s** | 61.1 / 56.5 / **67.4** | 1,570 / **2,760 tok/s** (`0.03s`) | [`workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable) + 2× 256+ GB M5 Ultra *(`215 GiB` cap, 4× TB5 RDMA EP=2, `108.2 GiB`/Mac, 2.5GbE)* | `K=8` (`8 / 32`) | **Async-NVMe (`4.00 GiB`)** | **39.6 tok/s** | 56.9 / 57.1 / **70.2** | 596 / **875 tok/s** (`0.03s`, `127.5K` `0.12s` warm) | [`workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json) |

## 3. Reproducing Benchmarks

Run the self-contained public benchmark harness against any running HybridAFD coordinator (or standalone OpenAI-compatible server):

```bash
# Full certification suite: 7 C=1 prompts, C=2/4/8 concurrency, and 8K/32K cold/warm prefill
python3 bench/run_bench.py --url http://127.0.0.1:8090 --no-thinking --out bench_result.json

# Authenticated remote coordinator
python3 bench/run_bench.py --url http://<gpu-ip>:8090 --no-thinking --api-key "$HYBRIDAFD_API_KEY"

# Fast 3-prompt smoke run (C=1, C=2/4, 4K prefill)
python3 bench/run_bench.py --url http://127.0.0.1:8090 --no-thinking --quick
```

## 4. Methodology, Precision & Per-Receipt Kernel Fingerprints

- **Zero-swap residency:** Every Mac worker run enforces `0.00 MB` swap delta (`sudo sysctl iogpu.wired_limit_mb=0`) and verifies `mac_reserve_overflows == 0` and `mac_max_mid_pass_growth == 0` via `/afd_stats`.
- **13/13 Exact Parity Scope & Arithmetic Caveats:** All TCP wire transfers use lossless raw BF16. All `13/13` `v0.1.0` receipts verify SHA-256 bit-exact greedy parity comparing **Adaptive DSpark-7 == undrafted** on the same HybridAFD engine and `K` split:
  - **`9` RTX profiles** (`7` TP=2 `2× RTX PRO 6000` + `2` TP=1 `1× RTX PRO 6000` / `SIM 1× RTX 5090`): `8/8` (`7/7` `C=1` prompts + `512`-token copy-rewrite).
  - **`4` DGX Spark profiles**: `7/7` `C=1` prompts (`parity.matched: "7/7"`) + `512`-token copy-rewrite (`copy_rewrite_matched: true`).
  - **Prefix-cache parity:** `cold == warm` exact parity is recorded on all **`13/13` receipts** (all `9` RTX profiles + all `4` DGX Spark profiles); `partial-LCP` exact parity is additionally recorded on the `2` TP=1 profiles (`2/13` receipts). See the per-receipt table in [`docs/models/deepseek-v41-flash.md`](models/deepseek-v41-flash.md#6-receipt-exact-parity-matrix).
  - Because CUDA and Metal use different floating-point reduction orders, HybridAFD is **not** bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`) or `TP` size can shift near-tie greedy tokens.
- **Per-Receipt `mxfp4` Kernel Fingerprints:**
  - **Current `v0.1.0` Kernel Fingerprint `95fb8c381713b4e6` (`9` RTX receipts — full throughput, per-topology `--no-drafts` `8/8` parity, true-cold nonce'd `0`-cached prefill & `8K cold == warm`):** All `6` Async-NVMe RTX profiles (`2mac_tb5_rdma_nvme`, `2mac_dual10gbe_nvme`, `nvme_engram`, `2mac_tb5_tcp_nvme`, `1x6000_tp1`, `sim5090_tp1`) and all `3` RTX RAM profiles (`2mac_tb5_rdma_v2`, `2mac_dual10gbe_dspark7`, `1mac_dspark7`) were measured end-to-end on the exact `v0.1.0` runtime binaries (`95fb8c381713b4e6`), including Metal SwiGLU `±10` function-constant clamping, per-level `/afd_reset_stats` Mac/wire counter zeroing, Engram async-NVMe row deduplication, and unique per-context prompt nonces (`cold_cached_tokens == 0`).
  - **Prior `bc2ebbab9703c726` (`4` `2× DGX Spark GB10` TP=2 receipts — throughput & exact parity measured at `bc2ebbab9703c726`):** `workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json`, `workstation_2spark_256g_deepseek_v41_flash_v2.json`, `workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json`, and `workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json` were measured exact (`7/7` `C=1` + `512`-token copy-rewrite + `cold == warm`) at `bc2ebbab9703c726`; DGX Spark true-cold nonce'd receipt refresh is scheduled for a follow-up benchmark pass once the DGX Spark nodes are back online.
- **Prompts & Smoke Scripts:** Exact certification prompts are published in [`bench/prompts.json`](../bench/prompts.json); standalone OpenAI smoke verification lives in [`bench/smoke_openai.py`](../bench/smoke_openai.py).
