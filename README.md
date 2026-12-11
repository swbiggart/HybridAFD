# HybridAFD (`v0.3.0`)

[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Follow on X](https://img.shields.io/badge/Follow_on_X-@woolsey-000000?logo=x&logoColor=white)](https://x.com/woolsey)

**Attention-FFN Disaggregation across NVIDIA Blackwell GPUs and Apple Silicon over standard TCP.**

HybridAFD keeps latency-critical attention, KV cache, shared experts, embeddings, and prefix layers `L0..K-1` on a Linux NVIDIA Blackwell GPU (`RTX PRO 6000`, `RTX 5090`, or `DGX Spark GB10`), while offloading remote routed Mixture-of-Experts layers `L_K..L_N` to an Apple Silicon Mac's unified memory (`48 GB`–`512 GB`) running custom Metal 4 / NAX kernels — unlocking frontier models that OOM either machine alone and accelerating long-context / batch throughput over standalone Macs with 0 MB macOS swap growth (`0.00 MB` Δswap).

<p align="center">
  <a href="#hybridafd-monitor"><img src="docs/assets/monitor-hero.svg" width="100%" alt="HybridAFD monitor — 2× RTX PRO 6000 + 2× sim-96 GB M5 Ultra EP=2 TB5 RDMA Overlap Waterfall TUI"></a><br>
  <em><a href="#hybridafd-monitor">HybridAFD Overlap Waterfall terminal monitor (<code>./hybridafd monitor --replay</code>)</a></em>
</p>

---

## Hardware Matrix

Pick your GPU row and **Single Mac (`1×`)** or **Dual Mac (`2×`, `EP=2`)** column, or see every verified profile in the **[Full Hardware Matrix →](docs/HARDWARE_MATRIX.md)**.


| GPU Host | `1×` Mac (`48–64 GB`) | `1×` Mac (`96–128 GB`) | `1×` Mac Studio (`256–512 GB`) | `2×` Mac Studio (`96+ GB` ea, `EP=2`) |
|---|---|---|---|---|
| **[1× RTX 5090 (`32 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-5090)** | <a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="165" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro"></a><br>**[Qwen4-35B-A3B FP8](docs/models/qwen4-35b.md)** · **`118.6 C=1 DF2` · `131.5` C=8 MTP-1 tok/s** *(SIM)* (`98.1` MTP-1) | <a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-5090-96g-m5-ultra/card.svg" width="165" alt="Nemotron-3-Super-120B on SIM 5090 + 96G M5 Ultra"></a><br>**[Nemotron-3-Super-120B NVFP4](docs/models/nemotron-3-super.md)** · **`114.0 C=1` · `156.6` C=4 tok/s** *(SIM)* | <a href="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="165" alt="DeepSeek-V4.1-Flash on sim-5090 (31.8G) + 512G Ultra (TP=1 K=0)"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`86.1 C=1` · `233.2` C=16 tok/s** *(SIM)*<br><sub><a href="docs/assets/cards/zai-org-glm-5-3-flash-fp8-sim-1-rtx-5090-512g-m5-ultra/card.svg">GLM-5.3-Flash FP8</a> · `57.0 C=1` · `84.4` C=8 *(SIM)*</sub> | `./hybridafd plan` |
| **[2× RTX 5090 (`64 GiB`)](docs/HARDWARE_MATRIX.md#2x-rtx-5090)** | `./hybridafd plan` | <a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg" width="165" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra"></a><br>**[Nemotron-3-Super-120B NVFP4](docs/models/nemotron-3-super.md)** · **`139.2 C=1` · `230.4` C=8 tok/s** *(SIM)* | `./hybridafd plan` | — |
| **[1× RTX PRO 6000 (`96 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-pro-6000)** | `./hybridafd plan` | <a href="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="165" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC)"></a><br>**[Qwen4-35B-A3B BF16](docs/models/qwen4-35b.md)** · **`202.4 C=1 DF2` · `291.9` C=8 DF2 tok/s** *(SIM)* (`150.2` MTP-1)<br><sub><a href="docs/assets/cards/tencent-hy4-flash-fp8-1-rtx-6000-max-q-128g-m5-max/card.svg">Hy4-flash FP8</a> · `52.9 C=1` · `111.1` C=8</sub> | <a href="docs/assets/cards/zai-org-glm-5-3-flash-fp8-1-rtx-6000-max-q-512g-m5-ultra/card.svg"><img src="docs/assets/cards/zai-org-glm-5-3-flash-fp8-1-rtx-6000-max-q-512g-m5-ultra/card.svg" width="165" alt="GLM-5.3-Flash on 1× RTX 6000 Max-Q + 512G M5 Ultra"></a><br>**[GLM-5.3-Flash FP8](docs/models/glm-5.3-flash.md)** · **`68.2 C=1` · `96.9` C=4 tok/s**<br><sub><a href="docs/assets/cards/minimax-m3-nvfp4-rtx-6000-max-q-studio-256-512g/card.svg">MiniMax-M3 NVFP4</a> · `42.3 C=1` · `87.3` C=8 *(SIM)*</sub> | — |
| **[2× RTX PRO 6000 (`192 GiB`)](docs/HARDWARE_MATRIX.md#2x-rtx-pro-6000)** | `./hybridafd plan` | <a href="docs/assets/cards/minimax-m3-nvfp4-2-rtx-6000-max-q-96g-m5-ultra/card.svg"><img src="docs/assets/cards/minimax-m3-nvfp4-2-rtx-6000-max-q-96g-m5-ultra/card.svg" width="165" alt="MiniMax-M3 on 2× RTX 6000 Max-Q + 96G M5 Ultra"></a><br>**[MiniMax-M3 NVFP4](docs/models/minimax-m3.md)** · **`77.8 C=1` · `116.6` C=8 tok/s** *(SIM)* | <a href="docs/assets/cards/amazon-ergo-1-1t-55b-active-2-rtx-pro-6000-1-512g-ultra-100gbe/card.svg"><img src="docs/assets/cards/amazon-ergo-1-1t-55b-active-2-rtx-pro-6000-1-512g-ultra-100gbe/card.svg" width="165" alt="Ergo 1.1T on 2× RTX PRO 6000 + 1× 512G Ultra (100GbE)"></a><br>**[Ergo 1.1T MXFP4](docs/models/ergo-1.1t.md)** · **`33.5 C=1` · `48.8` C=8 tok/s** | <a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="165" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× sim-96G Ultra (25G+ TB5 NIC + TB5 RDMA)"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`152.5 C=1` · `395.6` C=16 tok/s** *(SIM)*<br><sub><a href="docs/assets/cards/inkling-2-small-nvfp4-2-6000-2-256g-m5u-tb5-rdma/card.svg">Inkling-2-Small NVFP4</a> · `46.9 C=1` · `57.7` C=8 *(SIM)*</sub> |


*Have a different GPU/Mac combination? Solve your exact split offline:* `./hybridafd plan --vram <gpu-gib> --mac-ram <mac-gib> --model auto`

*Looking for additional DeepSeek-V4.1-Flash topologies (Dual 10GbE, TB5 TCP, 2× DGX Spark + 2× Mac, RAM Engram)? See [v0.1.0 Historical Reference →](docs/models/deepseek-v41-flash.md#4c-additional-measured-topologies-v010-historical-reference).*

---

## Supported Models


| Model | Parameters (Total / Active) | Official Checkpoint & Drafter | Context | Verified Profiles | Model Guide |
|---|---|---|---:|---:|---|
| **[DeepSeek-V4.1-Flash](docs/models/deepseek-v41-flash.md)**<br>[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | `685B` / `37B` active (`40L`, `384` experts, `188.8 GiB` Engram: Host-RAM or Async-NVMe) | `MXFP4` · Adaptive `DSpark-7` | `131K` | `2` hybrid | [**Setup & Profiles →**](docs/models/deepseek-v41-flash.md) |
| **[Qwen4-35B-A3B](docs/models/qwen4-35b.md)**<br>[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [`BF16`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `35B` / `3B` active (`40L` GDN+QSA, `256` experts, unmodified HF weights) | `FP8-B128` & Lossless `BF16` · Official `MTP-1` + opt-in `DFlash2` | `1M` (`2× 1M` / `4× 491K`) | `2` hybrid + `4` `--standalone` | [**Setup & Profiles →**](docs/models/qwen4-35b.md) |
| **[Nemotron-3-Super-120B](docs/models/nemotron-3-super.md)**<br>[`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) | `120B` / `12B` active (`88L` Mamba-2+GQA+LatentMoE, `512` experts) | `NVFP4` · Bundled **Native MTP** | `45K` (`1M` native) | `2` hybrid + `2` `--standalone` | [**Setup & Profiles →**](docs/models/nemotron-3-super.md) |
| **[MiniMax-M3](docs/models/minimax-m3.md)**<br>[`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) | `456B` / `15B` active (`60L`, `128` experts, `232.9 GiB` NVFP4) | `NVFP4` · `6L` `MiniMax-M3-DSpark` | `32K` | `2` hybrid + `1` `--standalone` | [**Setup & Profiles →**](docs/models/minimax-m3.md) |
| **[Ergo 1.1T](docs/models/ergo-1.1t.md)**<br>[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) | `1.1T` / `55B` active (`64L`, `256` experts, `583.0 GiB` MXFP4) | `MXFP4` · `5L` `Ergo-dspark` | `131K–1M` | `2` hybrid | [**Setup & Profiles →**](docs/models/ergo-1.1t.md) |
| **[Inkling-2 (Small & Mini)](docs/models/inkling2-small.md)**<br>[`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) · [`Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `512B` / `15B` Small (`48L`, `366.5 GiB`) · `34B` / `4.2B` Mini (`24L`, `18.8 GiB`) | `NVFP4 + MXFP8` · `5L`/`3L` `DSpark` | `262K–1M` | `4` hybrid + `2` `--standalone` | [**Setup & Profiles →**](docs/models/inkling2-small.md) |
| **[Hy4-flash](docs/models/hy4-flash.md)**<br>[`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8) | `267.4B` / `14.0B` active (`42L` LatentMoE, `61.5 GiB` FP8 / `118.0 GiB` BF16-equiv Engram) | `FP8-B128` · `5L` `DFly2` | `40K` (`131K` native) | `2` hybrid | [**Setup & Profiles →**](docs/models/hy4-flash.md) |
| **[GLM-5.3-Flash](docs/models/glm-5.3-flash.md)**<br>[`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) | `340B` / `15B` active (`45L`, `288` experts, unmodified HF FP8) | `FP8-B128` · `5L` `DFlash2` | `40K` (`131K` native) | `2` hybrid | [**Setup & Profiles →**](docs/models/glm-5.3-flash.md) |


*Every verified `v0.3.0` profile enforces exact `0-ULP` Metal parity, 0 MB macOS swap growth (`0.00 MB` Δswap), and roofline verification on NVIDIA Blackwell (`sm_120` RTX; `sm_121` DGX Spark binaries also ship without a `v0.3.0`-certified profile) and Apple Silicon Macs (Metal 4).*

---

## Featured Hardware Profiles

Representative verified setups — all running **lossless BF16 TCP wire**, **SHA-256 bit-exact speculative decoding**, and **0 MB macOS swap growth (`0.00 MB` Δswap)**. Click any card for the full SVG summary.


<table>
<thead>
<tr>
<th width="58%" align="left">Hardware Profile &amp; Measured Performance</th>
<th width="42%" align="right">Summary Card</th>
</tr>
</thead>
<tbody>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/fabric.svg" width="100%" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× sim-96G Ultra (25G+ TB5 NIC + TB5 RDMA)"><br>
<strong>2× RTX PRO 6000 Max-Q (192 GiB) + 2× sim-96 GB M5 Ultra (ConnectX-5 over TB5 PCIe + 4× TB5 RDMA EP=2, Host-RAM Engram) · DeepSeek-V4.1-Flash (685B)</strong><br>
<em><code>25G+ TB5 NIC: ConnectX-5 over Thunderbolt 5 PCIe (macOS AppleEthernetMLX5 DriverKit, MTU 2034, ~21–28.5 Gb/s sustained TCP, RTX ↔ Mac Rank 0) · 4× Thunderbolt 5 RDMA (320 Gb/s aggregate UC RDMA, Mac Rank 0 ↔ Mac Rank 1, EP=2)</code> · <code>K=22</code> · <code>186.3 / 61.2 GiB/Mac</code></em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>152.46 tok/s</strong> (<code>66.29</code> live OFF, <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>395.6 tok/s</strong> (<code>C=16</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>7,795</strong> / <strong>11,762 tok/s</strong> (<code>0.02s</code> / <code>0.06s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="400" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× sim-96G Ultra (25G+ TB5 NIC + TB5 RDMA) card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/fabric.svg" width="100%" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC)"><br>
<strong>1× RTX PRO 6000 Max-Q (96 GiB) + sim-96 GB M5 Ultra (ConnectX-5 over TB5 PCIe, ~21–28.5 Gb/s TCP) · Qwen4-35B-A3B (BF16)</strong><br>
<em><code>25G+ TB5 NIC: ConnectX-5 over Thunderbolt 5 PCIe (macOS AppleEthernetMLX5 DriverKit, MTU 2034, ~21–28.5 Gb/s sustained TCP)</code> · <code>K=32</code> · <code>92.2 / 12.2 GiB Mac</code></em> · <a href="benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>202.41 tok/s</strong> opt-in Adaptive DFlash2 (<code>150.20</code> MTP-1 · <code>94.94</code> live OFF · <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>291.9 tok/s</strong> (<code>C=8 DFlash2</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>8,247</strong> / <strong>9,757 tok/s</strong> (<code>0.14s</code> / <code>0.17s</code> MTP-1 warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="400" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC) card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/fabric.svg" width="100%" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro"><br>
<strong>SIM 1× RTX 5090 (31.8 GiB) + 48 GB M4 Pro (2.5 GbE) · Qwen4-35B-A3B (FP8)</strong><br>
<em><code>2.5 GbE Wired TCP (MTU 1500)</code> · <code>K=21</code> · <code>31.2 / 14.5 GiB Mac</code></em> · <a href="benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>118.63 tok/s</strong> opt-in Adaptive DFlash2 (<code>98.08</code> MTP-1 · <code>75.01</code> live OFF · <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>131.5 tok/s</strong> (<code>C=8 MTP-1</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>1,177</strong> / <strong>1,244 tok/s</strong> (<code>0.10s</code> / <code>0.26s</code> MTP-1 warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="400" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/fabric.svg" width="100%" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra"><br>
<strong>SIM 2× RTX 5090 Asym-TP2 (63.6 GiB CAP) + sim-96 GB M5 Ultra (78 GiB cap) · Nemotron-3-Super-120B (NVFP4)</strong><br>
<em><code>PCIe Gen5 x16 NCCL (TP=2) · 25G+ TB5 NIC: ConnectX-5 over Thunderbolt 5 PCIe (macOS AppleEthernetMLX5 DriverKit, MTU 2034)</code> · <code>asym K0=33/K1=61</code> · <code>63.3 / 19.8 GiB Mac</code></em> · <a href="benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>139.17 tok/s</strong> (<code>69.63</code> live OFF, <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>230.4 tok/s</strong> (<code>C=8</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>2,122</strong> / <strong>2,088 tok/s</strong> (<code>0.14s</code> / <code>0.08s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg" width="400" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra card"></a></td>
</tr>
</tbody>
</table>

> **All 27 verified hybrid + standalone profiles** are indexed in [**`docs/HARDWARE_MATRIX.md`**](docs/HARDWARE_MATRIX.md), [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md), and each model guide. For `25G+ TB5 NIC` / `25GbE+` Mac + Linux fabric tuning (`./hybridafd tune --check-fabric`), see [**`docs/HIGH_SPEED_FABRIC.md`**](docs/HIGH_SPEED_FABRIC.md).


### Single-Machine Standalone Mode (`--standalone`)

When a model already fits on a single host, `./hybridafd serve --standalone` runs the exact same CUDA Graphs / Metal 4 NAX + growing paged KV engine locally with zero conversion on unmodified official Hugging Face checkpoints (`0.00 MB` Δswap, `100%` SHA-256 bit-exact):

| Standalone Host (`--standalone`) | Model & Weights | C=1 Decode (`DFlash2` / `MTP-1` / `OFF`) | Peak Batch | 32K Cold (`MTP-1`) | 32K Warm (`MTP-1`) | Memory (`MTP-1`) |
|---|---|---:|---:|---:|---:|---|
| **[1× RTX PRO 6000 (`96 GiB`)](benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **334.1** / `251.9` / `179.1` | **439.3** (`C=8` MTP) | **15,059 tok/s** | `0.114s` *(DF2 `0.042s`)* | `63.5 GiB` VRAM |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **179.2** / `140.0` / `109.0` | **218.6** (`C=4` DF2) | **2,184 tok/s** | `0.107s` | `85.1 GiB` Mac |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json)** | Qwen4-35B **BF16** | **134.4** / `119.5` / `90.0` | **179.6** (`C=8` MTP) | **2,224 tok/s** | `0.107s` | `135.2 GiB` Mac |
| **[128 GB M5 Max](benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json)**\* | Qwen4-35B **FP8** | **133.7** / `100.6` / `73.2` | **162.2** (`C=4` DF2) | **932 tok/s** | `0.847s` | `44.7 GiB` Mac |

*\*Primary default is official bundled `MTP-1`; opt-in `DFlash2` (`--drafter`) is verified `7/7` per-prompt SHA-256 bit-exact on every row (`opt_in_drafter.c1.prompts`). On CUDA, `DFlash2` restores a fixed `10 MiB`/stream sliding-window ring (`cuda_dflash2.zig`) instead of `MTP-1`'s prefix-sized KV snapshot (`cuda_mtp.zig`), contributing alongside a largely context-independent warm-path difference (`0.042s` vs `0.114s` on RTX PRO 6000 at 32K, `58.0 GiB` peak VRAM observed with `AFD_LOCAL_LAYERS=40`). `128 GB M5 Max` uses async NVMe PLE offload (`4× 36K` primary, `44.7 GiB` physical footprint, `0.847s` 32K warm TTFT; `DFlash2` ran at `4× 40K`, `70.0 GiB` process RSS, `0.00 MB` Δswap; cold-disk vs warm-cache TTFT delta not A/B-isolated). Additional standalone baselines for `Nemotron-3-Super-120B`, `MiniMax-M3`, and `Inkling-2-Mini` (`9` total) — plus hybrid vs. standalone speedups, `32K` long-context decode trade-offs, and the `v0.3.0` Metal paged-KV prefill note — are indexed in [Benchmarks & Receipts](docs/BENCHMARKS.md) and the [Qwen4-35B-A3B Guide](docs/models/qwen4-35b.md).*

*SIM memory caps, wall-concurrency prompt-set disclosures, and roofline methodology are documented in [Benchmarks & Receipts](docs/BENCHMARKS.md).*

---

## Quick Start

HybridAFD uses a zero-SSH per-machine CLI with six subcommands (`plan`, `download`, `worker`, `serve`, `tune`, `monitor`). Each command runs strictly on the local machine where you invoke it.

**Requirements (Prebuilt Binaries):**
- **Mac:** Apple Silicon (`48 GB`–`512 GB`), **macOS `26.0+` (Metal 4)**, **Python `3.9+`**, and **`hf` CLI** (`pip install huggingface-hub`).
- **Linux GPU Host:** NVIDIA Blackwell (`sm_120` RTX or `sm_121` DGX Spark), **Ubuntu `24.04+`**, **CUDA `13.3` runtime** (or Docker + NVIDIA Container Toolkit), **Python `3.9+`**, and **`hf` CLI**.
- **Network:** Standard TCP/IP (`2.5GbE`, `10GbE`, or `25G+ TB5 NIC` via ConnectX-5 over TB5 PCIe; audit with `./hybridafd tune --check-fabric`). See [`docs/HIGH_SPEED_FABRIC.md`](docs/HIGH_SPEED_FABRIC.md) and [`docs/HARDWARE_AND_NETWORKING.md`](docs/HARDWARE_AND_NETWORKING.md) for 2-Mac `EP=2` (TB5 RDMA, TB5 TCP, Dual 10GbE, USB4) and experimental WSL2 guidance.

### 1. Plan Your Split Offline & Install Binaries

```bash
git clone https://github.com/swbiggart/HybridAFD.git
cd HybridAFD

# Inspect presets or compute an exact offline split for your hardware
./hybridafd plan --list-presets
./hybridafd plan --vram 192 --gpus 2 --mac-ram 512 --model deepseek-v41-flash --engram-offload auto

# Fetch checksum-verified prebuilt binaries on each machine (Mac darwin-arm64 / Linux sm_120 or sm_121)
python3 scripts/fetch_binaries.py --version v0.3.0
```

<details>
<summary>Alternative install options: Manual <code>curl</code> verification, Prebuilt GHCR Docker image, or Native Source Build</summary>

- **Manual `curl` + SHA-256 & SLSA attestation verification (macOS example):**
  ```bash
  curl -fSLO https://github.com/swbiggart/HybridAFD/releases/download/v0.3.0/hybridafd-v0.3.0-darwin-arm64.tar.gz
  curl -fSLO https://github.com/swbiggart/HybridAFD/releases/download/v0.3.0/SHA256SUMS.txt
  shasum -a 256 -c SHA256SUMS.txt --ignore-missing
  gh attestation verify hybridafd-v0.3.0-darwin-arm64.tar.gz -R swbiggart/HybridAFD
  mkdir -p .build/bin && tar -xzf hybridafd-v0.3.0-darwin-arm64.tar.gz -C .build/bin --strip-components=1
  # If downloaded via a web browser, clear macOS quarantine after verification:
  xattr -dr com.apple.quarantine .build/bin
  ```
- **Prebuilt multi-arch GHCR Docker image (`linux/amd64` `sm_120` & `linux/arm64` `sm_121`):**
  ```bash
  docker pull ghcr.io/swbiggart/hybridafd:0.3.0
  GPU_MODEL_DIR=/srv/models/deepseek-v41-flash-gpu-prepared \
  AFD_PEER_HOST=<MAC_LAN_IP> AFD_LOCAL_LAYERS=20 HYBRIDAFD_TOKEN=<WORKER_TOKEN> \
  docker compose -f docker/docker-compose.yml up
  ```
- **Build natively from source** (requires `git clone --recurse-submodules`, Zig `0.17.0`, Xcode Metal toolchain on Mac, CUDA `13.3` on Linux):
  ```bash
  bash scripts/build_mac.sh     # On Apple Silicon Mac
  bash scripts/build_cuda.sh    # On Linux GPU host (x86_64 sm_120a or aarch64 sm_121a)
  ```

</details>

### 2. Download or Point at Weights

```bash
# DeepSeek-V4.1-Flash example (use the K from your plan; K=20 shown):
./hybridafd download --model deepseek-v41-flash --role mac --local-layers 20 --dir ~/models/deepseek-v41-flash-mac
./hybridafd download --model deepseek-v41-flash --role gpu --local-layers 20 --dir /srv/models/deepseek-v41-flash-gpu
python3 slicer/prepare_dsv41_gpu.py --src /srv/models/deepseek-v41-flash-gpu \
  --dst /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --pack-engram
```

*For `Qwen4-35B-A3B`, both Mac and Linux load unmodified official Hugging Face checkpoints (`Qwen/Qwen4-35B-A3B` or `Qwen/Qwen4-35B-A3B-FP8`) directly with zero conversion — see [`docs/models/qwen4-35b.md`](docs/models/qwen4-35b.md).*

### 3. Start the Mac Worker & Linux Coordinator

**Terminal 1 — Apple Silicon Mac:**
```bash
sudo sysctl iogpu.wired_limit_mb=0   # One-time macOS wired memory unlock per reboot
./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac --local-layers 20 --gpus 2
```

**Terminal 2 — Linux GPU Host** (paste the one-liner printed by the Mac worker):
```bash
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --engram-offload auto --worker <MAC_LAN_IP>:29950
```

**Single-Machine `--standalone` (1× Mac or 1× CUDA GPU, no second host):**
```bash
# Run Qwen4-35B-A3B BF16 on a single Apple Silicon Mac (128 GB+) or Blackwell GPU (80 GiB+)
./hybridafd serve --model qwen4-35b-bf16 --weights ./Qwen4-35B-A3B --standalone

# Optional: download and enable third-party RadixArk DFlash2 drafter (pinned SHA-256 verified)
./hybridafd download --model qwen4-35b-bf16 --role drafter --drafter-id dflash2 --dir ./Qwen4-35B-A3B-Dflash2
./hybridafd serve --model qwen4-35b-bf16 --weights ./Qwen4-35B-A3B --standalone --drafter ./Qwen4-35B-A3B-Dflash2
```

### 4. Tune, Benchmark & Monitor

```bash
# Run per-chip Metal 4 Autotuning on Mac (<= 512 MiB synthetic GPU footprint)
./hybridafd tune --quant mxfp4

# Reproduce full C=1, C=2/4/8, and 8K/32K cold/warm benchmarks
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking

# Launch the SSH-native Overlap Waterfall TUI (or replay any receipt offline with zero hardware)
./hybridafd monitor --model deepseek-v41-flash
./hybridafd monitor --replay benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json --once
```

---

## HybridAFD Monitor

`./hybridafd monitor` is a zero-dependency terminal UI (no listening ports or HTTP server) showing the live **Overlap Waterfall** (`serial` vs `actual` decode step Gantt with exact `us_overlap_saved`), throughput sparkline, `Metal GPU ⊂ worker ⊂ RTT` latency bars, and per-node GDDR7 / Metal residency + swap guards. Supports `--once`, `--json`, authenticated `--worker [id=]host:port` probes, and `--replay <receipt.json>`.

---

## Exactness, Offline Operation & Security Defaults

- **100% Offline After Weight Download:** Zero telemetry, analytics, or update pings across the CLI, Metal worker, CUDA coordinator, and monitor.
- **Exact Parity Scope:** All TCP transfers carry lossless raw BF16 activations. Every published receipt is verified SHA-256 bit-exact comparing **speculative decoding `ON == OFF`** on the same engine and `K` split (`7/7` prompts), plus identical-prompt **`cold == warm`** prefix-cache exactness. *(Cross-device CUDA↔Metal reduction order and changing `K`/`TP` can differ at ULP level on near-tie greedy tokens vs. a single-machine run.)*
- **Authenticated by Default:** `./hybridafd serve` binds `127.0.0.1:28130` by default and requires `--api-key` / `HYBRIDAFD_API_KEY` for non-loopback binds; `./hybridafd worker` requires a shared `AFD_OP_HELLO` token (`HYBRIDAFD_TOKEN`) on non-loopback binds and supports `--allow-peer <gpu-ip>` (see [`SECURITY.md`](SECURITY.md)).

---

## Documentation & License

- **[Hardware Matrix](docs/HARDWARE_MATRIX.md)** — Full GPU × Mac lookup table and every verified profile grouped by GPU.
- **[DeepSeek-V4.1-Flash Model Guide](docs/models/deepseek-v41-flash.md)** — Architecture, shard prep, certified profiles with SVG cards, copy-paste launch commands, and parity matrix.
- **[Qwen4-35B-A3B Model Guide](docs/models/qwen4-35b.md)** — Official `FP8-B128` & lossless `BF16` direct-HF setup, split profiles + `--standalone` baseline, opt-in `DFlash2`, and parity matrix.
- **[Nemotron-3-Super-120B Model Guide](docs/models/nemotron-3-super.md)** — `NVFP4` LatentMoE + Native MTP drafter, asym-TP2 setup, split profiles + `--standalone` baseline.
- **[MiniMax-M3 Model Guide](docs/models/minimax-m3.md)** — `NVFP4` MoE + `6L` DSpark + growing paged KV, split profiles + `--standalone` baseline.
- **[Ergo 1.1T Model Guide](docs/models/ergo-1.1t.md)** — `1.1T` `MXFP4` + `Ergo-dspark`, single-Mac `K=16` & dual-Mac `EP=2` `TB5 RDMA` `1M`-context profiles.
- **[Inkling-2-Small](docs/models/inkling2-small.md) & [Inkling-2-Mini](docs/models/inkling2-mini.md) Model Guides** — `NVFP4 + MXFP8` + `5L`/`3L` `DSpark`, `262K–1M` context profiles + `--standalone` baselines.
- **[Hy4-flash Model Guide](docs/models/hy4-flash.md)** — Official `FP8-B128` + NVMe Engram + `DFly2` direct-HF setup and certified profiles.
- **[GLM-5.3-Flash Model Guide](docs/models/glm-5.3-flash.md)** — Official `FP8-B128` + `DFlash2` direct-HF setup and certified profiles.
- **[Benchmarks & Receipts](docs/BENCHMARKS.md)** · **[High-Speed Fabric](docs/HIGH_SPEED_FABRIC.md)** · **[Architecture](docs/ARCHITECTURE.md)** · **[Hardware & Networking](docs/HARDWARE_AND_NETWORKING.md)** · **[Versioning](docs/VERSIONING.md)**
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md) · [License (Apache-2.0)](LICENSE) · [Notice](NOTICE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
