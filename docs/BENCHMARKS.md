# HybridAFD Benchmarks & Receipts (`v0.4.1`)

HybridAFD `v0.4.1` ships a **9-family portfolio** (**[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md)**, **[Qwen4-35B-A3B](models/qwen4-35b.md)**, **[Nemotron-3-Super-120B](models/nemotron-3-super.md)**, **[MiniMax-M3](models/minimax-m3.md)**, **[Inkling-2-Small](models/inkling2-small.md)**, **[Inkling-2-Mini](models/inkling2-mini.md)**, **[Amazon Ergo 1.1T](models/ergo-1.1t.md)**, **[Tencent/Hy4-flash](models/hy4-flash.md)**, and **[zai-org/GLM-5.3-Flash](models/glm-5.3-flash.md)**) backed by **31 verified hybrid and standalone benchmark receipts** (`16` top-level matrix anchors + `2` non-anchor `Inkling-2-Mini` profiles + `1` non-anchor `Qwen4-35B` official-weights `BF16+FP8` hybrid sandwich on `SIM 1× RTX 5090` + `1` non-anchor `DeepSeek-V4.1-Flash-1214` `1× RTX PRO 6000 + sim-256 GB M5 Ultra` profile + `11` standalone baselines; the 4 `DeepSeek-V4.1-Flash-1214` profiles were freshly measured on the `v0.4.1` engine while unchanged model families retain their verified `v0.4.0` chip-scoped receipts—see per-model guides for exact certification scope). Every throughput figure in [`README.md`](../README.md), [`docs/HARDWARE_MATRIX.md`](HARDWARE_MATRIX.md), per-model guides, and `./hybridafd plan --list-presets` is backed 1-to-1 by a receipt validated by [`bench/validate_receipts.py`](../bench/validate_receipts.py). Configurations without an exact committed receipt are reported as `unmeasured` by `./hybridafd plan`.

> **Concurrency prompt-set & SIM cap disclosure:** Profiles marked `SIM` enforce hard GPU VRAM (`31.8 GiB`) and/or Mac wired-memory (`48` / `78` / `215 GiB`) caps at `0.00 MB` macOS swap growth (`0.00 MB` Δswap), with exact cap metadata and host bandwidth bounds recorded in every receipt JSON. Every concurrency figure in the tables below reports end-to-end wall throughput (`total_out_tokens / wall_s`).

---

## 1. DeepSeek-V4.1-Flash-1214 (`685B` / `37B` Active, `MXFP4` + Adaptive DSpark-7)

| Rig & Interconnect | Split (`K` Local / Remote) | `C=1` Code / Math / Prose | `C=2 / 4 / 8 / 16` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---:|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`) + **2× sim-96 GB M5 Ultra** *(`78G`/Mac cap, 25G+ TB5 NIC + 4× TB5 RDMA EP=2, Async-NVMe Engram)* | `K=22` (`22 / 18`) | **211.2** / `191.9` / `94.7` | 235.1 / 298.1 / 399.2 / **508.1** | **8,814** / **12,467 tok/s** (`0.035s`) | `186.4 GiB` / `61.2 GiB`/Mac | [`workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json) |
| 1× RTX PRO 6000 (`96 GiB`, TP=1) + **sim-256 GB M5 Ultra** *(`215G` cap, 25G+ TB5 NIC, Async-NVMe Engram)* | `K=10` (`10 / 30`) | **133.2** / `136.7` / `70.2` | 152.3 / 186.9 / 218.5 / **287.1** | **3,250** / **3,918 tok/s** (`0.035s`) | `93.9 GiB` / `202.2 GiB` Mac | [`workstation_deepseek_v41_flash_1x6000_tp1.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap, TP=1) + 512 GB M5 Ultra *(25G+ TB5 NIC, Async-NVMe Engram)* | `K=0` (`0 / 40`) | **106.2** / `111.7` / `58.5` | 117.9 / 149.8 / 169.9 / **198.4** | **2,076** / **2,512 tok/s** (`0.049s`) | `23.9 GiB` / `269.5 GiB` Mac | [`sim5090_deepseek_v41_flash_tp1.json`](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX, Disk-Cached Engram, `--vision`)* | Solo | **110.4** / `111.3` / `62.4` | 107.4 / 106.7 / **134.8** *(C=8)* | 1,362 / **1,544 tok/s** (`0.031s`) | `296.4 GiB` wired | [`standalone_m5ultra_512g_deepseek_v41_flash.json`](../benchmarks/baselines/standalone_m5ultra_512g_deepseek_v41_flash.json) |

## 2. Qwen4-35B-A3B (`FP8-B128`, Lossless `BF16`, & Official-Weights `BF16+FP8` Sandwiches + Official `MTP-1`)

| Rig & Interconnect | Quant & Split | `C=1` Code / Math / Prose (`DFlash2`) | Peak Batch (`C=2 / 4 / 8`) | `8K` / `32K` Cold Prefill (`MTP-1`; `32K` Warm) | Peak GPU / Mac (`MTP-1`) | Receipt |
|---|---|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`) *(Standalone GPU Baseline, CUDA Graphs)* | FP8 Solo | **375.7** / `414.4` / `196.8` *(MTP `260.3`)* | 362.4 / 484.6 / **507.7** *(DF2; MTP 474.3)* | 13,769 / **15,136 tok/s** (`0.047s` MTP; `0.039s` DF2\*) | `54.99 GiB` VRAM *(DF2 `56.94`)* | [`standalone_rtx6000_96g_qwen4_fp8.json`](../benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json) |
| **1× RTX PRO 6000** (`96 GiB`) *(Standalone Single-GPU Sandwich, `0-7` BF16)* | BF16+FP8 `K=8` | **357.7** / `388.4` / `191.0` *(MTP `239.1`)* | 384.6 / 484.3 / **506.8** *(DF2; MTP 460.1)* | 13,861 / **15,234 tok/s** (`0.049s` MTP; `0.042s` DF2\*) | `61.58 GiB` VRAM *(DF2 `59.98`)* | [`standalone_rtx6000_96g_qwen4_bf16_fp8_k8.json`](../benchmarks/baselines/standalone_rtx6000_96g_qwen4_bf16_fp8_k8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX, Paged KV)* | FP8 Solo | **187.5** / `197.3` / `110.9` *(MTP `139.3`)* | 181.3 / 223.3 / **226.5** *(DF2; MTP 227.3)* | 8,048 / **9,095 tok/s** (`0.096s` MTP; `0.090s` DF2) | `78.55 GiB` wired *(DF2 `56.79`)* | [`standalone_m5ultra_512g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX, Paged KV)* | BF16 Solo | **159.2** / `142.9` / `91.1` *(MTP `123.9`)* | 159.3 / 209.1 / **218.1** *(DF2; MTP 206.2)* | 8,635 / **9,830 tok/s** (`0.099s` MTP; `0.094s` DF2) | `109.29 GiB` wired *(DF2 `86.78`)* | [`standalone_m5ultra_512g_qwen4_bf16.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json) |
| 1× RTX PRO 6000 (`96 GiB`) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC, Paged KV, `4× 491K`)* | BF16 `K=32` | **232.5** / `274.5` / `130.5` *(MTP `159.1`)* | 268.6 / 329.7 / **333.5** *(DF2; MTP 297.8)* | 8,344 / **10,760 tok/s** (`0.068s` MTP; `0.062s` DF2\*) | `92.15 GiB` / `12.23 GiB` Mac | [`qwen4_35b_bf16_1x6000_m5ultra_100gbe.json`](../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC, `4× 131K`, non-anchor)* | BF16+FP8 `K=8` | **204.4** / `201.1` / `104.0` *(MTP `121.5`)* | 209.0 / 281.1 / **283.2** *(DF2; MTP 243.2 C=4)* | 5,198 / **6,392 tok/s** (`0.093s` MTP; `0.083s` DF2\*) | `30.94 GiB` / `24.23 GiB` Mac | [`qwen4_35b_bf16_fp8_knapsack_k8_sim5090_sim96g_m5ultra.json`](../benchmarks/receipts/qwen4_35b_bf16_fp8_knapsack_k8_sim5090_sim96g_m5ultra.json) |
| **128 GB M5 Max** *(Standalone Mac Baseline, Metal 4 NAX, Paged KV, NVMe PLE)* | FP8 Solo | **126.6** / `129.4` / `72.0` *(MTP `100.7`)* | 132.2 / 150.2 / **175.8** *(MTP; DF2 147.8)* | 3,286 / **3,397 tok/s** (`0.108s` MTP; `0.114s` DF2) | `54.58 GiB` wired *(DF2 `46.01`)* | [`standalone_m5max_128g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + **Real 48 GB M4 Pro** *(2.5GbE, OOM+OOM unlock, Paged KV)* | FP8 `K=21` | **133.8** / `140.0` / `79.4` *(MTP `100.0`)* | 134.3 / 152.1 / **163.1** *(MTP; DF2 161.5)* | 1,170 / **1,243 tok/s** (`0.154s` MTP; `0.139s` DF2\*) | `31.20 GiB` / `14.48 GiB` Mac *(DF2 `30.77`)* | [`qwen4_35b_fp8_sim5090_m4pro48.json`](../benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json) |

*\*On CUDA, `DFlash2` uses a fixed `10 MiB`/stream sliding-window ring (`cuda_dflash2.zig:RING_BYTES`) instead of `MTP-1`'s prefix-sized KV snapshot (`cuda_mtp.zig`). Full `opt_in_drafter` run configs, memory, and `7/7` per-prompt SHA-256 digests are recorded in each JSON. In `v0.4.0`, tiled Metal 4 NAX paged-KV prefill lifted standalone `512 GB M5 Ultra` 32K cold prefill to `9,095–9,830 tok/s` and `128 GB M5 Max` to `3,397 tok/s`, while multi-stream DFlash2 graphs lifted standalone `1× RTX PRO 6000` `C=8` wall throughput to `507.7` (FP8) / `506.8 tok/s` (`BF16+FP8 K=8`).*

## 3. Nemotron-3-Super-120B (`NVFP4` LatentMoE + Native `MTP`)

| Rig & Interconnect | Split | `C=1` Code / Math / Prose | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---:|---:|---:|---:|---|---|
| **SIM 2× RTX 5090** (`63.6 GiB`, asym-TP2) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K0=33 / K1=61` | **147.7** / `147.8` / `123.9` | 167.4 / 221.5 / **274.2** | 2,187 / **2,209 tok/s** (`0.051s`) | `31.7 + 31.6 GiB` / `19.8 GiB` | [`nemotron3_super_nvfp4_sim2x5090_m5ultra96.json`](../benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=21` | **118.1** / `121.6` / `105.9` | 140.3 / **190.0** / 183.5 | 3,039 / **3,085 tok/s** (`0.055s`) | `31.6 GiB` / `46.4 GiB` | [`nemotron3_super_nvfp4_sim5090_m5ultra96.json`](../benchmarks/receipts/nemotron3_super_nvfp4_sim5090_m5ultra96.json) |
| **1× RTX PRO 6000** (`96 GiB`, Standalone CUDA Baseline, `8× 40K`) | Solo | **188.4** / `194.1` / `167.2` | 228.9 / 327.5 / **423.7** | 5,371 / **5,582 tok/s** (`0.041s`) | `81.2 GiB` VRAM | [`standalone_rtx6000_96g_nemotron3_super_nvfp4.json`](../benchmarks/baselines/standalone_rtx6000_96g_nemotron3_super_nvfp4.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **55.5** / `55.5` / `55.4` | 83.9 / 118.7 / **146.4** | **1,716** / 1,687 tok/s (`0.127s`) | `76.7 GiB` wired | [`standalone_m5ultra_512g_nemotron3_super_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_nemotron3_super_nvfp4.json) |

## 4. MiniMax-M3 (`NVFP4` Exact MoE + 6L `MiniMax-M3-DSpark` + Growing Paged KV)

| Rig & Interconnect | Split & KV | `C=1` Code / Math / Prose | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=40`, Paged KV | **80.6** / `89.7` / `62.7` | 84.9 / 105.9 / **120.6** | 1,147 / **1,204 tok/s** (`0.272s`) | `92.4 + 92.4 GiB` / `76.6 GiB` | [`minimax_m3_nvfp4_2x6000_m5ultra96.json`](../benchmarks/receipts/minimax_m3_nvfp4_2x6000_m5ultra96.json) |
| 1× RTX PRO 6000 (`96 GiB`) + sim-256 GB M5 Ultra *(`215G` cap, 25G+ TB5 NIC)* | `K=17`, Paged KV | **54.9** / `67.5` / `43.8` | 57.4 / 68.5 / **85.9** | 887 / **947 tok/s** (`0.391s`) | `92.8 GiB` / `163.9 GiB` | [`minimax_m3_nvfp4_1x6000_maxq_256g.json`](../benchmarks/receipts/minimax_m3_nvfp4_1x6000_maxq_256g.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **36.1** / `36.6` / `35.1` | 46.3 / 56.0 / **62.3** | 1,166 / **1,206 tok/s** (`0.448s`) | `248.5 GiB` wired | [`standalone_m5ultra_512g_minimax_m3_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_minimax_m3_nvfp4.json) |

## 5. Inkling-2-Mini (`34B` / `4.2B` Active, `NVFP4 + MXFP8` Looped MoE + 3L `DSpark`, `anchor: false`)

| Rig & Interconnect | Split & Slots | `C=1` Code / Math / Prose | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (`96 GiB`) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC, `2× 1M`)* | `K=17` (`5-17,20-23`) | **108.9** / `108.2` / `88.5` | **142.5** / 132.4 / 135.0 | 3,006 / **3,296 tok/s** (`0.059s`) | `93.0 GiB` / `4.0 GiB` | [`inkling2_mini_nvfp4_1x6000_m5ultra96_1m.json`](../benchmarks/receipts/inkling2_mini_nvfp4_1x6000_m5ultra96_1m.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=17` (`0-16`) | **110.3** / `114.9` / `82.0` | 130.4 / 140.0 / **151.3** | 2,176 / **2,850 tok/s** (`0.103s`) | `30.4 GiB` / `5.8 GiB` | [`inkling2_mini_nvfp4_sim5090_m5ultra96.json`](../benchmarks/receipts/inkling2_mini_nvfp4_sim5090_m5ultra96.json) |
| **1× RTX PRO 6000** (`96 GiB`, Standalone CUDA Baseline, `8× 40K`) | Solo | **114.5** / `123.3` / `94.8` | 148.6 / 195.1 / **238.0** | 3,204 / **3,430 tok/s** (`0.048s`) | `36.4 GiB` VRAM | [`standalone_rtx6000_96g_inkling2_mini_nvfp4.json`](../benchmarks/baselines/standalone_rtx6000_96g_inkling2_mini_nvfp4.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **69.8** / `62.7` / `45.9` | 74.7 / 101.5 / **155.2** | **1,008** / 890 tok/s (`0.284s`) | `23.9 GiB` wired | [`standalone_m5ultra_512g_inkling2_mini_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_inkling2_mini_nvfp4.json) |

## 6. Inkling-2-Small (`~363 GiB` `NVFP4 + MXFP8` Looped MoE + 5L `DSpark`)

| Rig & Interconnect | Split & Slots | `C=1` Code / Math / Prose | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, PCIe P2P) + 2× 256 GB M5 Ultra *(25G+ TB5 NIC + 4× TB5 RDMA EP=2, `4× 262K`)* | `K=12` (`0-3,40-47`) | **52.7** / `49.2` / `37.5` | 56.8 / 61.7 / **63.8** | 803 / **929 tok/s** (`0.161s`) | `89.4 + 90.6 GiB` / `116.0 GiB`/Mac | [`inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma.json`](../benchmarks/receipts/inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + 512 GB M5 Ultra *(25G+ TB5 NIC)* | `K=0` (all remote) | **41.5** / `41.5` / `32.7` | 39.8 / 40.7 / **42.3** | 548 / **711 tok/s** (`0.232s`) | `30.3 GiB` / `350.8 GiB` | [`inkling2_small_nvfp4_sim5090_m5ultra512.json`](../benchmarks/receipts/inkling2_small_nvfp4_sim5090_m5ultra512.json) |

## 7. Amazon Ergo 1.1T (`1.1T` / `55B` Active, `MXFP4` + 5L `Ergo-dspark`)

| Rig & Interconnect | Split & Slots | `C=1` Code / Math / Prose | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + 2× 512 GB M5 Ultra *(25G+ TB5 NIC + 4× TB5 RDMA EP=2, `1M` paged KV)* | `K=9` (`9 / 55`) | **48.6** / `47.3` / `26.2` | 47.5 / 59.7 / **72.9** | 253 / **262 tok/s** (`0.174s`) | `187.4 GiB` / `235.4 GiB`/Mac | [`workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json`](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json) |
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + 1× 512 GB M5 Ultra *(25G+ TB5 NIC, `131K` paged KV)* | `K=16` (`16 / 48`) | **41.6** / `38.7` / `26.4` | 35.6 / 39.9 / **48.7** | 196 / **241 tok/s** (`0.181s`) | `187.4 GiB` / `409.4 GiB` | [`workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json`](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json) |

## 8. Tencent/Hy4-flash (`267.4B` / `14.0B` Active, `FP8-B128` + PCIe NVMe Engram + Built-in 5L `DFly2`)

| Rig & Interconnect | Split & KV | `C=1` Code / Math / Prose | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (`96 GiB`) + 128 GB M5 Max *(2.5GbE, PCIe NVMe Engram)* | `K=22`, Paged KV | **55.6** / `55.4` / `45.8` | 61.6 / 89.4 / **114.8** | 1,273 / **1,350 tok/s** (`0.789s`) | `91.1 GiB` / `67.9 GiB` | [`hy4_flash_fp8_1x6000_m5max128.json`](../benchmarks/receipts/hy4_flash_fp8_1x6000_m5max128.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-256 GB M5 Ultra *(25G+ TB5 NIC, PCIe NVMe Engram)* | `K=4`, Paged KV | **50.1** / `48.2` / `40.0` | 53.2 / 84.1 / **115.3** | 1,794 / **2,231 tok/s** (`0.556s`) | `31.7 GiB` / `128.7 GiB` | [`hy4_flash_fp8_sim5090_m5ultra256.json`](../benchmarks/receipts/hy4_flash_fp8_sim5090_m5ultra256.json) |

## 9. zai-org/GLM-5.3-Flash (`340B` / `15B` Active, `FP8-B128` + KDA + 5L `DFlash2`)

| Rig & Interconnect | Split & KV | `C=1` Code / Math / Prose | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (`96 GiB`) + 512 GB M5 Ultra *(25G+ TB5 NIC)* | `K=12`, Paged KV | **73.6** / `69.1` / `62.5` | 78.3 / 98.6 / **100.6** | 689 / **750 tok/s** (`1.827s`) | `92.0 GiB` / `223.3 GiB` | [`glm53_flash_fp8_1x6000_m5ultra512.json`](../benchmarks/receipts/glm53_flash_fp8_1x6000_m5ultra512.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + 512 GB M5 Ultra *(25G+ TB5 NIC)* | `K=3`, Paged KV | **61.0** / `64.7` / `44.6` | 61.4 / 84.5 / **89.1** | 570 / **612 tok/s** (`2.370s`) | `30.65 GiB` / `284.1 GiB` | [`glm53_flash_fp8_sim5090_m5ultra512.json`](../benchmarks/receipts/glm53_flash_fp8_sim5090_m5ultra512.json) |

---

## 10. Reproducing Benchmarks

```bash
# Full certification suite: 7 C=1 prompts, C=2/4/8 concurrency, and 8K/32K cold/warm prefill
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --out bench_result.json

# Authenticated remote coordinator
python3 bench/run_bench.py --url http://<gpu-ip>:28130 --no-thinking --api-key "$HYBRIDAFD_API_KEY"

# Fast 3-prompt smoke run (C=1, C=2/4, 4K prefill)
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking --quick
```

## 11. Methodology, Exact Parity & Per-Chip Kernel Fingerprints

- **Zero-swap residency:** Every Mac worker run enforces `0.00 MB` swap delta (`sudo sysctl iogpu.wired_limit_mb=0`) and verifies `mac_reserve_overflows == 0` and `mac_max_mid_pass_growth == 0` via `/afd_stats`.
- **Per-chip kernel fingerprints:** Every exported receipt (`20` hybrid profiles) and standalone baseline (`11` baselines) matches the stage-tree chip-scoped kernel fingerprints computed by [`tools/affected_benchmarks.py`](../tools/affected_benchmarks.py) (zero waivers; the 4 `DeepSeek-V4.1-Flash-1214` profiles were freshly measured on the `v0.4.1` engine while unchanged model families retain their verified `v0.4.0` chip-scoped fingerprints).
- **Exact parity scope:** All TCP transfers use lossless raw BF16. Drafted profiles verify `7/7` SHA-256 bit-exact greedy parity (`draft ON == OFF`) on the same engine and `K` split, plus identical-prompt `cold == warm` prefix-cache parity (`8K` and `32K`). Because CUDA and Metal use different floating-point reduction orders, HybridAFD is not bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`) or `TP` size can shift near-tie greedy tokens.
- **Machine-enforced fast context policy:** Every full receipt includes `>= 2` measured context rows (`8K` and `32K`), enforces `warm_ttft_s <= 50%` of `cold_ttft_s` for prompts `>= 7,500` tokens, and rejects any unmeasured restamp across `c1`, `concurrency`, `breakdown`, `context`, or `long_context`.
