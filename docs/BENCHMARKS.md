# HybridAFD Benchmarks & Receipts (`v0.3.0`)

HybridAFD `v0.3.0` ships a **7-family portfolio** (**[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md)**, **[Qwen4-35B-A3B](models/qwen4-35b.md)**, **[Nemotron-3-Super-120B](models/nemotron-3-super.md)**, **[MiniMax-M3](models/minimax-m3.md)**, **[Inkling-2-Mini](models/inkling2-mini.md)**, **[Inkling-2-Small](models/inkling2-small.md)**, and **[Amazon Ergo 1.1T](models/ergo-1.1t.md)**) backed by **25 live-certified hybrid and standalone benchmark receipts** (`16` hybrid profiles + `9` standalone baselines). Every throughput figure in [`README.md`](../README.md), [`docs/HARDWARE_MATRIX.md`](HARDWARE_MATRIX.md), per-model guides, and `./hybridafd plan --list-presets` is backed 1-to-1 by a receipt validated by [`bench/validate_receipts.py`](../bench/validate_receipts.py). Configurations without an exact committed receipt are reported as `unmeasured` by `./hybridafd plan`.

> **Concurrency prompt-set & SIM cap disclosure:** Profiles marked `SIM` enforce hard GPU VRAM (`31.8 GiB`) and/or Mac wired-memory (`48` / `78` / `215 GiB`) caps at `0.00 MB` macOS swap growth (`0.00 MB` Δswap), with exact cap metadata and host bandwidth bounds recorded in every receipt JSON. Every concurrency figure in the tables below reports end-to-end wall throughput (`total_out_tokens / wall_s`).

---

## 1. DeepSeek-V4.1-Flash (`685B` / `37B` Active, `MXFP4` + Adaptive DSpark-7)

| Rig & Interconnect | Split (`K` Local / Remote) | `C=1` Pooled (OFF) | `C=2 / 4 / 8 / 16` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---:|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`) + 2× 512 GB M5 Ultra *(25G+ TB5 NIC: ConnectX-5 via TB5 PCIe + 4× TB5 RDMA EP=2, Async-NVMe)* | `K=22` (`22 / 18`) | **147.7** (`61.1`) | 198.8 / 279.8 / 287.1 / **392.7** | **7,707** / **11,645 tok/s** (`0.067s`) | `186.1 GiB` / `61.2 GiB`/Mac | [`workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json) |
| 1× RTX PRO 6000 (`96 GiB`, TP=1) + sim-256 GB M5 Ultra *(`215 GiB` cap, 25G+ TB5 NIC, Async-NVMe)* | `K=10` (`10 / 30`) | **100.4** (`42.2`) | 119.6 / 164.4 / 190.3 / **234.1** | 2,822 / **3,331 tok/s** (`0.062s`) | `93.7 GiB` / `207.2 GiB` Mac | [`workstation_deepseek_v41_flash_1x6000_tp1.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap, TP=1) + 512 GB M5 Ultra *(25G+ TB5 NIC, Async-NVMe)* | `K=0` (`0 / 40`) | **85.1** (`35.9`) | 113.5 / 152.3 / 181.7 / **206.8** | 1,880 / **2,080 tok/s** (`0.061s`) | `23.8 GiB` / `276.2 GiB` Mac | [`sim5090_deepseek_v41_flash_tp1.json`](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) |

## 2. Qwen4-35B-A3B (`FP8-B128` & Lossless `BF16` + Official `MTP-1` + Opt-In `DFlash2`)

| Rig & Interconnect | Quant & Split | `C=1` (`MTP-1` / OFF / DFlash2) | `C=2 / 4 / 8` (Peak Batch) | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`) *(Standalone GPU Baseline, CUDA Graphs)* | FP8 Solo | **250.7** (`179.0` / **348.5**) | 321.9 / **389.4** / 388.0 | 13,929 / **16,797 tok/s** (`0.056s`) | `63.5 GiB` VRAM | [`standalone_rtx6000_96g_qwen4_fp8.json`](../benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | FP8 Solo | **142.5** (`112.2` / **170.9**) | 162.8 / 183.3 / **208.2** | 6,969 / **9,047 tok/s** (`0.096s`) | `85.1 GiB` unified | [`standalone_m5ultra_512g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | BF16 Solo | **122.0** (`92.8` / **146.2**) | 126.2 / 156.8 / **161.5** | 6,108 / **9,022 tok/s** (`0.101s`) | `135.2 GiB` unified | [`standalone_m5ultra_512g_qwen4_bf16.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json) |
| 1× RTX PRO 6000 (`96 GiB`) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC: ConnectX-5 via TB5 PCIe, `4× 480K`)* | BF16 `K=20` | **124.3** (`80.0` / **172.7**) | 177.0 / 194.8 / 214.3 (**248.9** `C=8` DF2) | 4,017 / **5,088 tok/s** (`0.166s`; `4,869` DF2) | `92.6 GiB` / `30.2 GiB` Mac | [`qwen4_35b_bf16_1x6000_m5ultra_100gbe.json`](../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json) |
| **128 GB M5 Max** *(Standalone Mac Baseline, Metal 4 NAX, NVMe PLE)* | FP8 Solo | **102.4** (`68.2` / **123.6**) | 129.0 / 137.4 / **138.2** (`130.5` `C=8` DF2) | 3,634 / **3,845 tok/s** (`0.120s`) | `44.7 GiB` unified | [`standalone_m5max_128g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + 128 GB M5 Max *(2.5GbE)* | FP8 `K=21` | **104.5** (`75.2` / **150.6**) | 136.3 / **186.6** / 168.1 (**197.9** `C=8` DF2) | 1,343 / **1,468 tok/s** (`0.112s`) | `31.6 GiB` / `14.5 GiB` Mac | [`qwen4_35b_fp8_sim5090_m5max128.json`](../benchmarks/receipts/qwen4_35b_fp8_sim5090_m5max128.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + **Real 48 GB M4 Pro** *(2.5GbE, OOM+OOM unlock)* | FP8 `K=21` | **105.7** (`75.8` / **124.7**) | 109.6 / 126.1 / **129.4** (**139.0** `C=8` DF2) | 1,075 / **1,176 tok/s** (`0.161s`) | `31.6 GiB` / `14.5 GiB` Mac | [`qwen4_35b_fp8_sim5090_m4pro48.json`](../benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json) |

## 3. Nemotron-3-Super-120B (`NVFP4` LatentMoE + Native `MTP`)

| Rig & Interconnect | Split | `C=1` (`MTP` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---:|---:|---:|---:|---|---|
| **SIM 2× RTX 5090** (`63.6 GiB`, asym-TP2) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K0=33 / K1=61` | **137.3** (`67.7`) | 165.4 / 223.0 / **265.6** | 2,178 / **2,184 tok/s** (`0.055s`) | `31.7 + 31.6 GiB` / `19.8 GiB` | [`nemotron3_super_nvfp4_sim2x5090_m5ultra96.json`](../benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=21` | **110.2** (`54.2`) | 132.9 / **156.1** / 156.1 | **2,952** / 2,677 tok/s (`0.069s`) | `31.6 GiB` / `46.4 GiB` | [`nemotron3_super_nvfp4_sim5090_m5ultra96.json`](../benchmarks/receipts/nemotron3_super_nvfp4_sim5090_m5ultra96.json) |
| **1× RTX PRO 6000** (`96 GiB`, Standalone CUDA Baseline, `128K`) | Solo | **183.4** (`87.3`) | 194.2 / **275.5** / 264.4 | 4,647 / **5,189 tok/s** (`0.267s`) | `85.7 GiB` VRAM | [`standalone_rtx6000_96g_nemotron3_super_nvfp4.json`](../benchmarks/baselines/standalone_rtx6000_96g_nemotron3_super_nvfp4.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **55.5** (`55.5`) | 83.9 / 118.8 / **119.0** | **1,723** / 1,689 tok/s (`0.129s`) | `78.5 GiB` unified | [`standalone_m5ultra_512g_nemotron3_super_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_nemotron3_super_nvfp4.json) |

## 4. MiniMax-M3 (`NVFP4` Exact MoE + 6L `MiniMax-M3-DSpark`)

| Rig & Interconnect | Split & Slots | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=40` (`2× 32K`) | **75.7** (`41.1`) | 80.9 / 85.6 / **86.0** | 1,022 / **1,145 tok/s** (`0.364s`) | `91.0 + 91.0 GiB` / `76.6 GiB` | [`minimax_m3_nvfp4_2x6000_m5ultra96.json`](../benchmarks/receipts/minimax_m3_nvfp4_2x6000_m5ultra96.json) |
| 1× RTX PRO 6000 (`96 GiB`) + sim-256 GB M5 Ultra *(`215G` cap, 25G+ TB5 NIC)* | `K=17` (`2× 33K`) | **49.3** (`29.1`) | 53.4 / 55.8 / **55.8** | 924 / **942 tok/s** (`0.401s`) | `89.9 GiB` / `163.9 GiB` | [`minimax_m3_nvfp4_1x6000_maxq_256g.json`](../benchmarks/receipts/minimax_m3_nvfp4_1x6000_maxq_256g.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **36.3** (`36.7`) | 46.2 / 55.9 / **56.1** | 1,157 / **1,203 tok/s** (`0.433s`) | `254.0 GiB` unified | [`standalone_m5ultra_512g_minimax_m3_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_minimax_m3_nvfp4.json) |

## 5. Inkling-2-Mini (`28B` / `4B` Active, `NVFP4 + MXFP8` Looped MoE + 3L `DSpark`)

| Rig & Interconnect | Split & Slots | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (`96 GiB`) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC, `2× 1M`)* | `K=17` (`5-17,20-23`) | **92.8** (`63.3`) | 115.7 / 117.6 / **121.6** | 1,425 / **1,504 tok/s** (`0.149s`) | `92.3 GiB` / `4.0 GiB` | [`inkling2_mini_nvfp4_1x6000_m5ultra96_1m.json`](../benchmarks/receipts/inkling2_mini_nvfp4_1x6000_m5ultra96_1m.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=17` (`0-16`) | **97.1** (`60.7`) | 119.5 / **133.0** / 129.8 | 1,224 / **1,469 tok/s** (`0.179s`) | `29.7 GiB` / `5.8 GiB` | [`inkling2_mini_nvfp4_sim5090_m5ultra96.json`](../benchmarks/receipts/inkling2_mini_nvfp4_sim5090_m5ultra96.json) |
| **1× RTX PRO 6000** (`96 GiB`, Standalone CUDA Baseline, `128K`) | Solo | **104.6** (`71.0`) | 134.5 / 172.6 / **175.2** | 1,407 / **1,444 tok/s** (`0.050s`) | `41.8 GiB` VRAM | [`standalone_rtx6000_96g_inkling2_mini_nvfp4.json`](../benchmarks/baselines/standalone_rtx6000_96g_inkling2_mini_nvfp4.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **61.4** (`39.1`) | 75.3 / **115.2** / 102.9 | **1,014** / 890 tok/s (`0.288s`) | `19.2 GiB` unified | [`standalone_m5ultra_512g_inkling2_mini_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_inkling2_mini_nvfp4.json) |

## 6. Inkling-2-Small (`~384 GB` `NVFP4 + MXFP8` Looped MoE + 5L `DSpark`)

| Rig & Interconnect | Split & Slots | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, PCIe P2P) + 2× 256 GB M5 Ultra *(25G+ TB5 NIC + 4× TB5 RDMA EP=2)* | `K=12` (`0-3,40-47`) | **45.8** (`26.5`) | 53.7 / 58.3 / **62.4** | 520 / **629 tok/s** (`0.234s`) | `88.4 + 90.7 GiB` / `116.0 GiB`/Mac | [`inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma.json`](../benchmarks/receipts/inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + 512 GB M5 Ultra *(25G+ TB5 NIC)* | `K=0` (all remote) | **37.0** (`23.1`) | 39.4 / 41.3 / **42.4** | 538 / **655 tok/s** (`0.244s`) | `29.7 GiB` / `350.8 GiB` | [`inkling2_small_nvfp4_sim5090_m5ultra512.json`](../benchmarks/receipts/inkling2_small_nvfp4_sim5090_m5ultra512.json) |

## 7. Amazon Ergo 1.1T (`1.1T` / `55B` Active, `MXFP4` + 5L `Ergo-dspark`)

| Rig & Interconnect | Split & Slots | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + 2× 512 GB M5 Ultra *(25G+ TB5 NIC + 4× TB5 RDMA EP=2, `1M` paged KV)* | `K=9` (`9 / 55`) | **39.2** (`19.9`) | 47.8 / 59.8 / **73.5** | 302 / **346 tok/s** (`0.172s`) | `187.4 GiB` / `235.4 GiB`/Mac | [`workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json`](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json) |
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + 1× 512 GB M5 Ultra *(25G+ TB5 NIC, `131K` paged KV)* | `K=16` (`16 / 48`) | **32.4** (`18.7`) | 34.5 / 39.9 / **48.6** | 200 / **239 tok/s** (`0.175s`) | `187.4 GiB` / `409.4 GiB` | [`workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json`](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json) |

---

## 8. Reproducing Benchmarks

```bash
# Full certification suite: 7 C=1 prompts, C=2/4/8 concurrency, and 8K/32K cold/warm prefill
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --out bench_result.json

# Authenticated remote coordinator
python3 bench/run_bench.py --url http://<gpu-ip>:28130 --no-thinking --api-key "$HYBRIDAFD_API_KEY"

# Fast 3-prompt smoke run (C=1, C=2/4, 4K prefill)
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --quick
```

## 9. Methodology, Exact Parity & Per-Chip Kernel Fingerprints

- **Zero-swap residency:** Every Mac worker run enforces `0.00 MB` swap delta (`sudo sysctl iogpu.wired_limit_mb=0`) and verifies `mac_reserve_overflows == 0` and `mac_max_mid_pass_growth == 0` via `/afd_stats`.
- **Unified `v0.3.0` per-chip kernel fingerprints:** Every exported receipt (`16` hybrid profiles) and standalone baseline (`9` baselines) matches the stage-tree chip-scoped kernel fingerprints computed by [`tools/affected_benchmarks.py`](../tools/affected_benchmarks.py) (`25/25 fresh`, zero waivers).
- **Exact parity scope:** All TCP transfers use lossless raw BF16. Drafted profiles verify `7/7` SHA-256 bit-exact greedy parity (`draft ON == OFF`) on the same engine and `K` split, plus identical-prompt `cold == warm` prefix-cache parity (`8K` and `32K`). Because CUDA and Metal use different floating-point reduction orders, HybridAFD is not bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`) or `TP` size can shift near-tie greedy tokens.
- **Machine-enforced fast context policy:** Every full receipt includes `>= 2` measured context rows (`8K` and `32K`), enforces `warm_ttft_s <= 50%` of `cold_ttft_s` for prompts `>= 7,500` tokens, and rejects any unmeasured restamp across `c1`, `concurrency`, `breakdown`, `context`, or `long_context`.
