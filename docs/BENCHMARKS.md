# HybridAFD Benchmarks & Receipts (`v0.2.0`)

HybridAFD `v0.2.0` ships a curated **2-family portfolio** (**[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md)**, **[Qwen4-35B-A3B](models/qwen4-35b.md)**) backed by **12 verified hybrid + standalone benchmark receipts**. Every throughput figure in [`README.md`](../README.md), [`docs/HARDWARE_MATRIX.md`](HARDWARE_MATRIX.md), per-model guides, and `./hybridafd plan --list-presets` is backed 1-to-1 by a Roofline-verified JSON receipt validated by [`bench/validate_receipts.py`](../bench/validate_receipts.py). Configurations without an exact committed receipt are reported as `unmeasured` by `./hybridafd plan`.

---

## 1. DeepSeek-V4.1-Flash (`685B` / `37B` Active, `MXFP4` + Adaptive DSpark-7)

| Rig & Interconnect | Split (`K` Local / Remote) | `C=1` Pooled (OFF) | `C=2 / 4 / 8 / 16` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---:|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`) + 2× 512 GB M5 Ultra *(10GbE + 4× TB5 RDMA EP=2, Async-NVMe)* | `K=22` (`22 / 18`) | **142.1** (`63.0`) | 174.9 / 203.2 / 211.7 / **284.1** | 7,221 / **11,470 tok/s** (`0.09s`) | `186.1 GiB` / `61.2 GiB`/Mac | [`workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json) |
| 1× RTX PRO 6000 (`96 GiB`, TP=1) + sim-256 GB M5 Ultra *(`215 GiB` cap, 10GbE, Async-NVMe)* | `K=10` (`10 / 30`) | **97.7** (`42.2`) | 135.7 / 144.2 / 156.5 / **197.3** | 2,289 / **2,630 tok/s** (`0.08s`) | `93.7 GiB` / `207.2 GiB` Mac | [`workstation_deepseek_v41_flash_1x6000_tp1.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap, TP=1) + 512 GB M5 Ultra *(10GbE, Async-NVMe)* | `K=0` (`0 / 40`) | **81.7** (`35.7`) | 120.7 / 134.7 / 147.0 / **202.9** | 1,418 / **1,541 tok/s** (`0.09s`) | `23.8 GiB` / `276.2 GiB` Mac | [`sim5090_deepseek_v41_flash_tp1.json`](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) |
| 2× DGX Spark GB10 (`243.4 GiB`, 400G RoCEv2) + 128 GB M5 Max *(2.5GbE, Async-NVMe)* | `K=25` (`25 / 15`) | **37.1** (`16.0`) | 50.6 / 53.3 / **65.0** / — | 1,410 / **2,080 tok/s** (`0.27s`) | `235.8 GiB` / `101.4 GiB` Mac | [`workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json`](../benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json) |

## 2. Qwen4-35B-A3B (`FP8-B128` & Lossless `BF16` + Official `MTP-1` + Opt-In `DFlash2`)

| Rig & Interconnect | Quant & Split | `C=1` (`MTP-1` / OFF / DFlash2) | `C=2 / 4 / 8` (Peak Batch) | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`) *(Standalone GPU Baseline, CUDA Graphs)* | FP8 Solo | **252.4** (`180.5` / **350.1**) | 291.8 / 333.4 / 352.3 (**375.0** `C=8` DF2) | 16,230 / **18,506 tok/s** (`0.04s`) | `63.1 GiB` VRAM | [`standalone_rtx6000_96g_qwen4_fp8.json`](../benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | FP8 Solo | **140.7** (`109.9` / **174.4**) | 158.1 / 188.1 / 177.3 (**191.8** `C=8` DF2) | 8,487 / **9,242 tok/s** (`0.10s`) | `83.1 GiB` unified | [`standalone_m5ultra_512g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | BF16 Solo | **118.8** (`86.5` / **142.4**) | 133.5 / 147.5 / 158.4 (**170.7** `C=8` DF2) | 8,827 / **10,243 tok/s** (`0.10s`) | `115.2 GiB` unified | [`standalone_m5ultra_512g_qwen4_bf16.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json) |
| 1× RTX PRO 6000 (`96 GiB`) + sim-96 GB M5 Ultra *(`78G` cap, 10GbE, `2× 1M`)* | BF16 `K=20` | **118.5** (`77.2` / **156.4**) | 136.7 / 151.7 / 143.3 (**186.0** `C=2` DF2) | 3,211 / **4,040 tok/s** (`0.17s`) | `93.6 GiB` / `30.2 GiB` Mac | [`qwen4_35b_bf16_1x6000_m5ultra_1m.json`](../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_1m.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 10GbE)* | BF16 `K=10` | **103.6** (`65.4` / **128.1**) | 124.2 / **165.8** / 156.3 (`157.3` `C=8` DF2) | 2,818 / **2,906 tok/s** (`0.17s`) | `31.6 GiB` / `45.2 GiB` Mac | [`qwen4_35b_bf16_sim5090_m5ultra_10gbe.json`](../benchmarks/receipts/qwen4_35b_bf16_sim5090_m5ultra_10gbe.json) |
| **128 GB M5 Max** *(Standalone Mac Baseline, Metal 4 NAX, NVMe PLE)* | FP8 Solo | **99.1** (`74.1` / **123.6**) | 110.9 / **122.4** / 107.9 (`117.8` `C=2` DF2) | **4,613** / 4,340 tok/s (`0.11s`) | `44.7 GiB` unified | [`standalone_m5max_128g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + 128 GB M5 Max *(2.5GbE)* | FP8 `K=21` | **95.7** (`75.2` / **143.8**) | 104.3 / 136.2 / 139.5 (**148.7** `C=8` DF2) | 1,372 / **1,452 tok/s** (`0.19s`) | `31.6 GiB` / `14.5 GiB` Mac | [`qwen4_35b_fp8_sim5090_m5max128.json`](../benchmarks/receipts/qwen4_35b_fp8_sim5090_m5max128.json) |
| 1× RTX PRO 6000 (`96 GiB`) + 128 GB M5 Max *(2.5GbE, `4× 648K`)* | FP8 `K=20` | **94.7** (`73.8` / **147.0**) | 103.2 / 142.6 / 130.7 (**152.4** `C=4` DF2) | 1,317 / **1,407 tok/s** (`0.20s`) | `93.5 GiB` / `15.2 GiB` Mac | [`qwen4_35b_fp8_1x6000_m5max128.json`](../benchmarks/receipts/qwen4_35b_fp8_1x6000_m5max128.json) |

---

## 3. Reproducing Benchmarks

```bash
# Full certification suite: 7 C=1 prompts, C=2/4/8 concurrency, and 8K/32K cold/warm prefill
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --out bench_result.json

# Authenticated remote coordinator
python3 bench/run_bench.py --url http://<gpu-ip>:28130 --no-thinking --api-key "$HYBRIDAFD_API_KEY"

# Fast 3-prompt smoke run (C=1, C=2/4, 4K prefill)
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --quick
```

## 4. Methodology, Exact Parity & Per-Chip Kernel Fingerprints

- **Zero-swap residency:** Every Mac worker run enforces `0.00 MB` swap delta (`sudo sysctl iogpu.wired_limit_mb=0`) and verifies `mac_reserve_overflows == 0` and `mac_max_mid_pass_growth == 0` via `/afd_stats`.
- **Unified `v0.2.0` per-chip kernel fingerprints:** Every exported receipt and standalone baseline matches the stage-tree chip-scoped kernel fingerprints computed by [`tools/affected_benchmarks.py`](../tools/affected_benchmarks.py) (`12/12 fresh`, zero waivers).
- **Exact parity scope:** All TCP transfers use lossless raw BF16. Drafted profiles verify `8/8` SHA-256 bit-exact greedy parity (`draft ON == OFF`) on the same engine and `K` split, plus identical-prompt `cold == warm` prefix-cache parity (`8K` and `32K`). Because CUDA and Metal use different floating-point reduction orders, HybridAFD is not bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`) or `TP` size can shift near-tie greedy tokens.
- **Machine-enforced fast context policy:** Every full receipt includes `>= 2` measured context rows (`8K` and `32K`), enforces `warm_ttft_s <= 50%` of `cold_ttft_s` for prompts `>= 7,500` tokens, and rejects any unmeasured restamp across `c1`, `concurrency`, `breakdown`, `context`, or `long_context`.
