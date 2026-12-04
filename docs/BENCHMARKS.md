# HybridAFD Benchmarks & Receipts (`v0.1.0`)

HybridAFD `v0.1.0` ships with **[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md) (`685B` total / `37B` active, MXFP4 + Adaptive DSpark-7)** across **13 exact-parity hardware profiles**. Every throughput figure in [`README.md`](../README.md), [`docs/models/deepseek-v41-flash.md`](models/deepseek-v41-flash.md), and `./hybridafd plan --list-presets` is backed 1-to-1 by a **Roofline-verified** JSON receipt in `benchmarks/receipts/` (empirical DRAM/wire/DVFS roofline + concurrency scaling + warm-prefix cache bounds validated by [`bench/validate_receipts.py`](../bench/validate_receipts.py)). Configurations without an exact committed receipt are reported as `unmeasured` by `./hybridafd plan`.

*More models and hardware profiles are planned for later releases.*

## 1. Uncapped Hardware Receipts (`4` Profiles)

Both the NVIDIA Blackwell GPU host(s) and Apple Silicon Mac(s) ran at native, uncapped memory capacity (`0.00 MB` Mac swap, lossless BF16 TCP wire, exact parity vs. undrafted decode on the same engine and `K` split):

| Rig & Interconnect | Split (`K` Local / Remote) | Engram Mode (Host RSS) | `C=1` Pooled | `C=2 / 4 / 8` (Peak) | `8K` / `32K` True-Cold Prefill (`8K` Warm TTFT) | Receipt |
|---|---:|---|---:|---:|---:|---|
| 2× RTX PRO 6000 (`192 GiB`) + 2× 512 GB M5 Ultra *(10GbE + 4× TB5 RDMA EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | RTX RAM (`185.1 GiB`) | **134.4 tok/s** | 160.2 / 183.7 / 202.6 (**257.0** @ C=16) | 5,614 / **10,698 tok/s** (`0.13s`) | [`workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 2× 512 GB M5 Ultra *(Dual 10GbE Striped, zero TB5, EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | RTX RAM (`185.4 GiB`) | **130.6 tok/s** | 172.2 / 190.6 / 213.6 (**262.5** @ C=16) | 4,966 / **9,778 tok/s** (`0.12s`) | [`workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 1× 512 GB M5 Ultra *(10GbE, `138.2 GiB` Mac)* | `K=20` (`20 / 20`) | RTX RAM (`185.4 GiB`) | **126.3 tok/s** | 169.6 / 188.7 / 188.2 (**234.1** @ C=16) | 5,841 / **10,492 tok/s** (`0.13s`) | [`workstation_deepseek_v41_flash_1mac_dspark7.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_1mac_dspark7.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable / `256 GB` nominal, 400G RoCEv2) + Real 128 GB M5 Max *(2.5GbE, `101.4 GiB` Mac)* | `K=25` (`25 / 15`) | **Async-NVMe (`6.77 GiB`)** | **37.5 tok/s** | 40.7 / 54.6 / **61.7** | 1,456 / **2,396 tok/s** (`0.23s`) | [`workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json) |

## 2. Enforced Capacity-Cap Receipts (`9` Profiles)

Every run below enforced a hard memory/VRAM cap in the worker or coordinator on either the Apple Silicon Mac (`96 GB` / `78.0 GiB` wired cap or `256 GB` / `215.0 GiB` wired cap on `512 GB M5 Ultra` hardware sharing the identical `1,228 GB/s` unified memory bus, with `0.00 MB` swap and `0` overflows) or the GPU (`31.8 GiB` VRAM cap on Blackwell GB202 `RTX PRO 6000`, labeled **`SIM 1× RTX 5090`**). For `1× RTX PRO 6000` `K=10`, the Mac worker loaded only the active `L10..39` slice (`207.2 GiB <= 215.0 GiB` cap). Exact cap metadata is recorded in each JSON receipt. All `2× DGX Spark GB10` runs reflect `243.4 GiB` usable combined unified memory (`256 GB` nominal).

| Rig (With Explicit Cap Disclosure) | Split (`K` Local / Remote) | Engram Mode (Host RSS) | `C=1` Pooled | `C=2 / 4 / 8` (Peak) | `8K` / `32K` (+ `126K`) True-Cold Prefill (`8K` Warm TTFT) | Receipt |
|---|---:|---|---:|---:|---:|---|
| 2× RTX PRO 6000 (`192 GiB`) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, 10GbE + 4× TB5 RDMA auto-GID EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.7` C=1 / `4.8 GiB` peak)** | **133.6 tok/s** | 161.7 / 184.4 / 201.7 (**250.4** @ C=16) | 5,651 / 10,459 / **12,025** @ 126K (`0.13s`, `0.43s` @ 126K) | [`workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, Dual 10GbE Striped, zero TB5, EP=2, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.7` C=1 / `3.2 GiB` peak)** | **130.8 tok/s** | 171.9 / 193.8 / 205.8 (**266.6** @ C=16) | 4,909 / **9,658 tok/s** (`0.13s`) | [`workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 1× 256+ GB M5 Ultra *(`215 GiB` cap, 10GbE, `138.2 GiB` Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.7` C=1 / `3.1 GiB` peak)** | **124.8 tok/s** | 160.2 / 181.4 / 181.4 (**233.4** @ C=16) | 5,702 / **10,115 tok/s** (`0.13s`) | [`workstation_deepseek_v41_flash_nvme_engram.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_nvme_engram.json) |
| 2× RTX PRO 6000 (`192 GiB`) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, 10GbE + TB5 Plain TCP `--ep-transport tcp`, zero `rdma_ctl`, `67.9 GiB`/Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`1.7` C=1 / `3.1 GiB` peak)** | **124.3 tok/s** | 167.2 / 197.6 / 204.7 (**260.1** @ C=16) | 5,730 / **10,267 tok/s** (`0.12s`) | [`workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json) |
| 1× RTX PRO 6000 (`96 GiB`, TP=1) + 1× 256+ GB M5 Ultra *(`215 GiB` cap, 10GbE, `L10..39` sliced, `207.2 GiB` Mac)* | `K=10` (`10 / 30`) | **Async-NVMe (`1.0` C=1 / `2.1 GiB` peak)** | **94.9 tok/s** | 126.6 / 147.3 / **144.6** | 2,157 / **2,588 tok/s** (`0.14s`) | [`workstation_deepseek_v41_flash_1x6000_tp1.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` CAP, `22.14 GiB` peak VRAM, TP=1) + 1× 512 GB M5 Ultra *(10GbE, `276.2 GiB` Mac)* | `K=0` (`0 / 40`) | **Async-NVMe (`1.0` C=1 / `2.1 GiB` peak)** | **79.5 tok/s** | 109.9 / 132.8 / **142.1** | 1,376 / **1,544 tok/s** (`0.15s`) | [`sim5090_deepseek_v41_flash_tp1.json`](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable) + 1× 256+ GB M5 Ultra *(`215 GiB` cap, 2.5GbE, `138.2 GiB` Mac)* | `K=20` (`20 / 20`) | **Async-NVMe (`6.76 GiB`)** | **40.2 tok/s** | 52.2 / 59.0 / **68.8** | 536 / **2,335 tok/s** (`0.21s`) | [`workstation_2spark_256g_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_256g_deepseek_v41_flash_v2.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable) + 2× 96+ GB M5 Ultra *(`78 GiB` cap, 4× TB5 RDMA EP=2, `67.9 GiB`/Mac, 2.5GbE)* | `K=20` (`20 / 20`) | **Async-NVMe (`6.78 GiB`)** | **41.1 tok/s** | 53.8 / 61.0 / **69.7** | 1,489 / **2,410 tok/s** (`0.24s`) | [`workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json) |
| 2× DGX Spark GB10 (`243.4 GiB` usable) + 2× 256+ GB M5 Ultra *(`215 GiB` cap, 4× TB5 RDMA EP=2, `108.2 GiB`/Mac, 2.5GbE)* | `K=8` (`8 / 32`) | **Async-NVMe (`6.74 GiB`)** | **39.6 tok/s** | 57.4 / 61.6 / **65.8** | 601 / **703 tok/s** (`0.25s`) | [`workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json) |

## 3. Reproducing Benchmarks

Run the self-contained public benchmark harness against any running HybridAFD coordinator (or standalone OpenAI-compatible server):

```bash
# Full certification suite: 7 C=1 prompts, C=2/4/8 concurrency, and 8K/32K cold/warm prefill
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --out bench_result.json

# Authenticated remote coordinator
python3 bench/run_bench.py --url http://<gpu-ip>:28130 --no-thinking --api-key "$HYBRIDAFD_API_KEY"

# Fast 3-prompt smoke run (C=1, C=2/4, 4K prefill)
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --quick
```

## 4. Methodology, Precision & Per-Receipt Kernel Fingerprints

### Zero-Swap Residency, Prompts & Unified `v0.1.0` `mxfp4` Fingerprint (`2235597dde2b5d88`)

- **Zero-swap residency:** Every Mac worker run enforces `0.00 MB` swap delta (`sudo sysctl iogpu.wired_limit_mb=0`) and verifies `mac_reserve_overflows == 0` and `mac_max_mid_pass_growth == 0` via `/afd_stats`.
- **Unified `v0.1.0` certification (all `13/13` receipts):** All `9` RTX PRO 6000 profiles (`6` Async-NVMe + `3` RTX RAM) and all `4` `2× DGX Spark GB10` TP=2 profiles were freshly re-certified end-to-end on the staged `v0.1.0` public export tree (`kernel_fingerprint=2235597dde2b5d88`, verified identical between lab and public export), with live-verified Mac Metal 4 autotuning (`AFD_OP_WORKER_INFO` `tuning_loaded=true`) and CUDA autotuning (`sm_120_mxfp4.json` / `sm_121_mxfp4.json`), unique per-context prompt nonces (`cold_cached_tokens == 0`), and fresh measured post-refactor empirical roofline floors (`tune_metal --mode bench-parity-cost`).
- **Prompts & smoke scripts:** Exact certification prompts are published in [`bench/prompts.json`](../bench/prompts.json); standalone OpenAI smoke verification lives in [`bench/smoke_openai.py`](../bench/smoke_openai.py).

### 13/13 Exact Parity Scope & Arithmetic Caveats

- **Drafted vs. undrafted parity:** All TCP wire transfers use lossless raw BF16. All `13/13` `v0.1.0` receipts verify SHA-256 bit-exact greedy parity (`8/8`: `7/7` `C=1` prompts + `512`-token copy-rewrite) comparing **Adaptive DSpark-7 == undrafted** on the same HybridAFD engine and `K` split.
- **Prefix-cache parity:** `8K` identical-prompt `cold == warm` bit-exact parity is verified live on all **`13/13` receipts** (`9` RTX + `4` DGX Spark), plus `126K` (`128K` tier) cold/warm prefill & cache-hit verification on `2mac_tb5_rdma_nvme`. See the per-receipt table in [`docs/models/deepseek-v41-flash.md`](models/deepseek-v41-flash.md#6-receipt-exact-parity-matrix).
- **Cross-backend & split caveats:** Because CUDA and Metal use different floating-point reduction orders, HybridAFD is **not** bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`) or `TP` size can shift near-tie greedy tokens.

## 5. Machine-Enforced Fast Context Policy

All release-certification receipts are validated against HybridAFD's machine-enforced Fast Context Policy across [`bench/validate_receipts.py`](../bench/validate_receipts.py), [`tools/pr_receipt_diff.py`](../tools/pr_receipt_diff.py), and [`tools/preflight.py`](../tools/preflight.py):

1. **No `512K` or `1M` cold prefill sweeps** in standard release certification.
2. **Non-waivable minimum context rows:** Every full Roofline-verified receipt must include `>= 2` measured context rows across `metrics.context` or `metrics.long_context[]`, including labels matching `^8k\b` and `^32k\b` (case-insensitive).
3. **50% warm-cache gate on both schemas:** `warm_ttft_s <= 50%` of `cold_ttft_s` is enforced identically across both `metrics.context` and `metrics.long_context[]` for prompts `>= 7,500` tokens.
4. **Active-model `default_context` coverage:** Every active release model in `models/catalog.json` must have at least one measured receipt containing a context row with `prompt_tokens >= 0.9 * default_context`.
5. **Machine-checkable `>= 262K` capacity proof:** Receipts declaring `config.max_context >= 262144` or `claims_long_context: true` must include non-waivable `metrics.capacity_proof: { "context_tokens": int, "kv_alloc_gib": float, "swap_mb": 0.0 }` (rendered on the benchmark SVG card).
6. **Any-section anti-restamp check:** When `kernel_fingerprint` changes without a valid structured `parity_reverified_at_kernel_fingerprint` evidence block (`{ fingerprint, verified_utc, smoke_rig, matched_shas, c1_tok_s }`), any byte-identical non-null section across `c1`, `concurrency`, `breakdown`, `context`, or `long_context` is rejected as an unmeasured restamp.
