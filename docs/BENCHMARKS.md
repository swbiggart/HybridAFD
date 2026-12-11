# HybridAFD Benchmarks & Receipts (`v0.3.0`)

HybridAFD `v0.3.0` ships a **9-family portfolio** (**[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md)**, **[Qwen4-35B-A3B](models/qwen4-35b.md)**, **[Nemotron-3-Super-120B](models/nemotron-3-super.md)**, **[MiniMax-M3](models/minimax-m3.md)**, **[Inkling-2-Small](models/inkling2-small.md)**, **[Inkling-2-Mini](models/inkling2-mini.md)**, **[Amazon Ergo 1.1T](models/ergo-1.1t.md)**, **[Tencent/Hy4-flash](models/hy4-flash.md)**, and **[zai-org/GLM-5.3-Flash](models/glm-5.3-flash.md)**) backed by **27 live-certified hybrid and standalone benchmark receipts** (`16` top-level matrix anchors + `2` non-anchor `Inkling-2-Mini` profiles + `9` standalone baselines). Every throughput figure in [`README.md`](../README.md), [`docs/HARDWARE_MATRIX.md`](HARDWARE_MATRIX.md), per-model guides, and `./hybridafd plan --list-presets` is backed 1-to-1 by a receipt validated by [`bench/validate_receipts.py`](../bench/validate_receipts.py). Configurations without an exact committed receipt are reported as `unmeasured` by `./hybridafd plan`.

> **Concurrency prompt-set & SIM cap disclosure:** Profiles marked `SIM` enforce hard GPU VRAM (`31.8 GiB`) and/or Mac wired-memory (`48` / `78` / `215 GiB`) caps at `0.00 MB` macOS swap growth (`0.00 MB` Δswap), with exact cap metadata and host bandwidth bounds recorded in every receipt JSON. Every concurrency figure in the tables below reports end-to-end wall throughput (`total_out_tokens / wall_s`).

---

## 1. DeepSeek-V4.1-Flash (`685B` / `37B` Active, `MXFP4` + Adaptive DSpark-7)

| Rig & Interconnect | Split (`K` Local / Remote) | `C=1` Pooled (OFF) | `C=2 / 4 / 8 / 16` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---:|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`) + **2× sim-96 GB M5 Ultra** *(`78G`/Mac cap, 25G+ TB5 NIC + 4× TB5 RDMA EP=2, Host-RAM Engram, CUDA Segment Graphs)* | `K=22` (`22 / 18`) | **152.5** (`66.3`) | 201.3 / 278.6 / 283.3 / **395.6** | **7,795** / **11,762 tok/s** (`0.062s`) | `186.3 GiB` / `61.2 GiB`/Mac | [`workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json`](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap, TP=1) + 512 GB M5 Ultra *(25G+ TB5 NIC, Host-RAM Engram, CUDA Segment Graphs)* | `K=0` (`0 / 40`) | **86.1** (`41.6`) | 109.0 / 146.9 / 179.3 / **233.2** | 1,860 / **2,101 tok/s** (`0.135s`) | `23.9 GiB` / `276.2 GiB` Mac | [`sim5090_deepseek_v41_flash_tp1.json`](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) |

## 2. Qwen4-35B-A3B (`FP8-B128` & Lossless `BF16` + Official `MTP-1` + Growing Paged KV)

| Rig & Interconnect | Quant & Split | `C=1` (`DFlash2` / `MTP-1` / OFF) | Peak Batch (`C=2 / 4 / 8`) | `8K` / `32K` Cold Prefill (`MTP-1`; `32K` Warm) | Peak GPU / Mac (`MTP-1`) | Receipt |
|---|---|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`) *(Standalone GPU Baseline, CUDA Graphs)* | FP8 Solo | **334.1** / `251.9` / `179.1` | 324.8 / 376.3 / **439.3** *(MTP; DF2 420.9)* | 13,028 / **15,059 tok/s** (`0.114s` MTP; `0.042s` DF2\*) | `63.5 GiB` VRAM *(DF2 `58.0`)* | [`standalone_rtx6000_96g_qwen4_fp8.json`](../benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX, Paged KV)* | FP8 Solo | **179.2** / `140.0` / `109.0` | 168.3 / **218.6** / 211.3 *(DF2; MTP 206.5)* | 2,256 / **2,184 tok/s** (`0.107s`) | `85.1 GiB` unified | [`standalone_m5ultra_512g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX, Paged KV)* | BF16 Solo | **134.4** / `119.5` / `90.0` | 129.6 / 156.8 / **179.6** *(MTP; DF2 174.9)* | 2,266 / **2,224 tok/s** (`0.107s`) | `135.2 GiB` unified | [`standalone_m5ultra_512g_qwen4_bf16.json`](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json) |
| 1× RTX PRO 6000 (`96 GiB`) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC, Paged KV, `4× 491K`)* | BF16 `K=32` | **202.4** / `150.2` / `94.9` | 236.7 / 274.3 / **291.9** *(DF2; MTP 256.0)* | 8,247 / **9,757 tok/s** (`0.168s` MTP; `0.061s` DF2\*) | `92.2 GiB` / `12.2 GiB` Mac | [`qwen4_35b_bf16_1x6000_m5ultra_100gbe.json`](../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json) |
| **128 GB M5 Max** *(Standalone Mac Baseline, Metal 4 NAX, Paged KV, NVMe PLE)* | FP8 Solo | **133.7** / `100.6` / `73.2` | 124.1 / **162.2** / 152.4 *(DF2; MTP 150.9)* | 997 / **932 tok/s** (`0.847s` cold-NVMe) | `44.7 GiB` unified | [`standalone_m5max_128g_qwen4_fp8.json`](../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + **Real 48 GB M4 Pro** *(2.5GbE, OOM+OOM unlock, Paged KV)* | FP8 `K=21` | **118.6** / `98.1` / `75.0` | 129.7 / 108.1 / **131.5** *(MTP; DF2 127.5)* | 1,177 / **1,244 tok/s** (`0.263s` MTP; `0.149s` DF2\*) | `31.2 GiB` / `14.5 GiB` Mac *(DF2 `30.8`)* | [`qwen4_35b_fp8_sim5090_m4pro48.json`](../benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json) |

*\*On CUDA, `DFlash2` uses a fixed `10 MiB`/stream sliding-window ring (`cuda_dflash2.zig:RING_BYTES`) instead of `MTP-1`'s prefix-sized KV snapshot (`cuda_mtp.zig`), which contributes alongside a largely context-independent warm-path difference to the lower observed CUDA 32K warm TTFTs (`0.042s` vs `0.114s` RTX PRO 6000, `0.061s` vs `0.168s` BF16 hybrid, `0.149s` vs `0.263s` sim-5090 hybrid; `8K→32K` warm gap `52→72 ms`, `101→107 ms`, `34→114 ms`). Observed RTX PRO 6000 standalone DFlash2 peak VRAM was `58.0 GiB` (`63.5 GiB` primary MTP-1 / `58.03 GiB` undrafted; DFlash2 ran with `AFD_LOCAL_LAYERS=40` and omits MTP-1's full-context KV pool). At `32K` context, `DFlash2` decode is slower than `MTP-1` on `sim-5090 + 48 GB M4 Pro` (`67.1–70.0` vs `91.6–91.7 tok/s`) and slightly slower on `128 GB M5 Max` warm (`76.7` vs `79.2 tok/s`), while remaining faster on `1× RTX PRO 6000` (`316.9` vs `252.4`) and `BF16` hybrid (`205.7` vs `156.4`). Full `opt_in_drafter` run configs, memory, and `7/7` per-prompt SHA-256 digests are recorded in each JSON. Note on `v0.3.0` standalone Mac Qwen4 cold prefill: migrating standalone Metal Qwen4 onto shared growing paged KV (`coordinators/qwen4/metal_gpu.zig:indexedPaged`) boosts `C=8` batch throughput (`161.5 → 179.6 tok/s` BF16 on M5 Ultra; `138.2 → 150.9 tok/s` FP8 on M5 Max) and enables zero-copy prefix sharing, while currently using a 128-row-chunked Metal paged attention prefill kernel (`~2,184–2,224 tok/s` at 32K on M5 Ultra, `~932 tok/s` on M5 Max vs `~9,000` / `~3,845 tok/s` on contiguous `v0.2.2`). HybridAFD CUDA attention (`1× RTX PRO 6000 + M5 Ultra`) reaches `9,757 tok/s` (`MTP-1`) / `10,224 tok/s` (`DFlash2`) at 32K.*

## 3. Nemotron-3-Super-120B (`NVFP4` LatentMoE + Native `MTP`)

| Rig & Interconnect | Split | `C=1` (`MTP` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---:|---:|---:|---:|---|---|
| **SIM 2× RTX 5090** (`63.6 GiB`, asym-TP2) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K0=33 / K1=61` | **139.2** (`69.6`) | 160.9 / 189.6 / **230.4** | **2,122** / 2,088 tok/s (`0.084s`) | `31.7 + 31.6 GiB` / `19.8 GiB` | [`nemotron3_super_nvfp4_sim2x5090_m5ultra96.json`](../benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=21` | **114.0** (`57.9`) | 136.4 / **156.6** / 151.6 | 2,853 / **2,964 tok/s** (`0.156s`) | `31.7 GiB` / `46.4 GiB` | [`nemotron3_super_nvfp4_sim5090_m5ultra96.json`](../benchmarks/receipts/nemotron3_super_nvfp4_sim5090_m5ultra96.json) |
| **1× RTX PRO 6000** (`96 GiB`, Standalone CUDA Baseline, `128K`) | Solo | **183.4** (`87.1`) | 226.2 / 333.0 / **426.4** | 5,329 / **5,593 tok/s** (`0.074s`) | `85.7 GiB` VRAM | [`standalone_rtx6000_96g_nemotron3_super_nvfp4.json`](../benchmarks/baselines/standalone_rtx6000_96g_nemotron3_super_nvfp4.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **55.3** (`55.4`) | 83.8 / 116.8 / **145.5** | **1,718** / 1,684 tok/s (`0.135s`) | `78.5 GiB` unified | [`standalone_m5ultra_512g_nemotron3_super_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_nemotron3_super_nvfp4.json) |

## 4. MiniMax-M3 (`NVFP4` Exact MoE + 6L `MiniMax-M3-DSpark` + Growing Paged KV)

| Rig & Interconnect | Split & KV | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=40`, Paged KV | **77.8** (`40.8`) | 78.9 / 104.5 / **116.6** | 1,091 / **1,131 tok/s** (`0.384s`) | `91.0 + 91.0 GiB` / `76.6 GiB` | [`minimax_m3_nvfp4_2x6000_m5ultra96.json`](../benchmarks/receipts/minimax_m3_nvfp4_2x6000_m5ultra96.json) |
| 1× RTX PRO 6000 (`96 GiB`) + sim-256 GB M5 Ultra *(`215G` cap, 25G+ TB5 NIC)* | `K=17`, Paged KV | **42.3** (`29.5`) | 53.2 / 68.2 / **87.3** | 796 / **822 tok/s** (`0.498s`) | `89.9 GiB` / `163.9 GiB` | [`minimax_m3_nvfp4_1x6000_maxq_256g.json`](../benchmarks/receipts/minimax_m3_nvfp4_1x6000_maxq_256g.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **36.0** (`36.4`) | 44.9 / 55.2 / **61.6** | 1,154 / **1,175 tok/s** (`0.453s`) | `254.0 GiB` unified | [`standalone_m5ultra_512g_minimax_m3_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_minimax_m3_nvfp4.json) |

## 5. Inkling-2-Mini (`28B` / `4B` Active, `NVFP4 + MXFP8` Looped MoE + 3L `DSpark`, `anchor: false`)

| Rig & Interconnect | Split & Slots | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (`96 GiB`) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC, `2× 1M`)* | `K=17` (`5-17,20-23`) | **94.0** (`63.2`) | 118.8 / **119.8** / 117.1 | 1,434 / **1,524 tok/s** (`0.154s`) | `92.3 GiB` / `14.9 GiB` | [`inkling2_mini_nvfp4_1x6000_m5ultra96_1m.json`](../benchmarks/receipts/inkling2_mini_nvfp4_1x6000_m5ultra96_1m.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-96 GB M5 Ultra *(`78G` cap, 25G+ TB5 NIC)* | `K=17` (`0-16`) | **96.4** (`60.1`) | 116.5 / 130.1 / **137.6** | 1,448 / **1,548 tok/s** (`0.102s`) | `31.1 GiB` / `14.9 GiB` | [`inkling2_mini_nvfp4_sim5090_m5ultra96.json`](../benchmarks/receipts/inkling2_mini_nvfp4_sim5090_m5ultra96.json) |
| **1× RTX PRO 6000** (`96 GiB`, Standalone CUDA Baseline, `128K`) | Solo | **104.4** (`70.9`) | 133.4 / 171.4 / **205.4** | 1,397 / **1,451 tok/s** (`0.124s`) | `41.8 GiB` VRAM | [`standalone_rtx6000_96g_inkling2_mini_nvfp4.json`](../benchmarks/baselines/standalone_rtx6000_96g_inkling2_mini_nvfp4.json) |
| **512 GB M5 Ultra** *(Standalone Mac Baseline, Metal 4 NAX)* | Solo | **60.8** (`38.2`) | 73.6 / 112.4 / **152.5** | **1,005** / 887 tok/s (`0.295s`) | `19.2 GiB` unified | [`standalone_m5ultra_512g_inkling2_mini_nvfp4.json`](../benchmarks/baselines/standalone_m5ultra_512g_inkling2_mini_nvfp4.json) |

## 6. Inkling-2-Small (`~363 GiB` `NVFP4 + MXFP8` Looped MoE + 5L `DSpark`)

| Rig & Interconnect | Split & Slots | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, PCIe P2P) + 2× 256 GB M5 Ultra *(25G+ TB5 NIC + 4× TB5 RDMA EP=2, `4× 262K`)* | `K=12` (`0-3,40-47`) | **46.9** (`28.0`) | 51.4 / 57.3 / **57.7** | 561 / **639 tok/s** (`0.247s`) | `89.3 + 90.6 GiB` / `116.0 GiB`/Mac | [`inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma.json`](../benchmarks/receipts/inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + 512 GB M5 Ultra *(25G+ TB5 NIC)* | `K=0` (all remote) | **40.5** (`27.0`) | 41.3 / 42.3 / **43.9** | 554 / **689 tok/s** (`0.301s`) | `31.6 GiB` / `350.8 GiB` | [`inkling2_small_nvfp4_sim5090_m5ultra512.json`](../benchmarks/receipts/inkling2_small_nvfp4_sim5090_m5ultra512.json) |

## 7. Amazon Ergo 1.1T (`1.1T` / `55B` Active, `MXFP4` + 5L `Ergo-dspark`)

| Rig & Interconnect | Split & Slots | `C=1` (`DSpark` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + 2× 512 GB M5 Ultra *(25G+ TB5 NIC + 4× TB5 RDMA EP=2, `1M` paged KV)* | `K=9` (`9 / 55`) | **40.6** (`18.9`) | 42.5 / 55.8 / **70.9** | 249 / **255 tok/s** (`0.276s`) | `187.4 GiB` / `235.4 GiB`/Mac | [`workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json`](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json) |
| 2× RTX PRO 6000 (`192 GiB`, TP=2) + 1× 512 GB M5 Ultra *(25G+ TB5 NIC, `131K` paged KV)* | `K=16` (`16 / 48`) | **33.5** (`17.3`) | 34.5 / 41.4 / **48.8** | 198 / **243 tok/s** (`0.274s`) | `187.4 GiB` / `409.4 GiB` | [`workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json`](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json) |

## 8. Tencent/Hy4-flash (`267.4B` / `14.0B` Active, `FP8-B128` + PCIe NVMe Engram + Built-in 5L `DFly2`)

| Rig & Interconnect | Split & KV | `C=1` (`DFly2` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (`96 GiB`) + 128 GB M5 Max *(2.5GbE, PCIe NVMe Engram)* | `K=22`, Paged KV | **52.9** (`37.0`) | 62.5 / 86.1 / **111.1** | 510 / **738 tok/s** (`0.836s`) | `91.1 GiB` / `67.9 GiB` | [`hy4_flash_fp8_1x6000_m5max128.json`](../benchmarks/receipts/hy4_flash_fp8_1x6000_m5max128.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + sim-256 GB M5 Ultra *(25G+ TB5 NIC, PCIe NVMe Engram)* | `K=4`, Paged KV | **47.0** (`35.0`) | 53.7 / 81.9 / **110.8** | 609 / **935 tok/s** (`0.636s`) | `31.7 GiB` / `128.7 GiB` | [`hy4_flash_fp8_sim5090_m5ultra256.json`](../benchmarks/receipts/hy4_flash_fp8_sim5090_m5ultra256.json) |

## 9. zai-org/GLM-5.3-Flash (`340B` / `15B` Active, `FP8-B128` + KDA + 5L `DFlash2`)

| Rig & Interconnect | Split & KV | `C=1` (`DFlash2` / OFF) | `C=2 / 4 / 8` | `8K` / `32K` Cold Prefill (`32K` Warm) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (`96 GiB`) + 512 GB M5 Ultra *(25G+ TB5 NIC)* | `K=12`, Paged KV | **68.2** (`36.4`) | 75.8 / **96.9** / 73.7 | 655 / **721 tok/s** (`2.060s`) | `92.0 GiB` / `223.3 GiB` | [`glm53_flash_fp8_1x6000_m5ultra512.json`](../benchmarks/receipts/glm53_flash_fp8_1x6000_m5ultra512.json) |
| **SIM 1× RTX 5090** (`31.8 GiB` cap) + 512 GB M5 Ultra *(25G+ TB5 NIC)* | `K=3`, Paged KV | **57.0** (`29.0`) | 60.1 / 77.6 / **84.4** | 549 / **594 tok/s** (`2.490s`) | `30.7 GiB` / `284.1 GiB` | [`glm53_flash_fp8_sim5090_m5ultra512.json`](../benchmarks/receipts/glm53_flash_fp8_sim5090_m5ultra512.json) |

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
- **Unified `v0.3.0` per-chip kernel fingerprints:** Every exported receipt (`18` hybrid profiles) and standalone baseline (`9` baselines) matches the stage-tree chip-scoped kernel fingerprints computed by [`tools/affected_benchmarks.py`](../tools/affected_benchmarks.py) (`27/27 fresh`, zero waivers).
- **Exact parity scope:** All TCP transfers use lossless raw BF16. Drafted profiles verify `7/7` SHA-256 bit-exact greedy parity (`draft ON == OFF`) on the same engine and `K` split, plus identical-prompt `cold == warm` prefix-cache parity (`8K` and `32K`). Because CUDA and Metal use different floating-point reduction orders, HybridAFD is not bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`) or `TP` size can shift near-tie greedy tokens.
- **Machine-enforced fast context policy:** Every full receipt includes `>= 2` measured context rows (`8K` and `32K`), enforces `warm_ttft_s <= 50%` of `cold_ttft_s` for prompts `>= 7,500` tokens, and rejects any unmeasured restamp across `c1`, `concurrency`, `breakdown`, `context`, or `long_context`.
