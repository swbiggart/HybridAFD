# HybridAFD (`v0.4.0`)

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

<!-- HYBRIDAFD:README_MATRIX:START -->

| GPU Host | `1×` Mac (`48–64 GB`) | `1×` Mac (`96–128 GB`) | `1×` Mac Studio (`256–512 GB`) | `2×` Mac Studio (`96+ GB` ea, `EP=2`) |
|---|---|---|---|---|
| **[1× RTX 5090 (`32 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-5090)** | <a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="165" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro"></a><br>**[Qwen4-35B-A3B FP8](docs/models/qwen4-35b.md)** · **`133.8 code DF2` · `163.1` C=8 MTP-1 tok/s** *(SIM)* (`100.0` MTP-1) | <a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-5090-96g-m5-ultra/card.svg" width="165" alt="Nemotron-3-Super-120B on SIM 5090 + 96G M5 Ultra"></a><br>**[Nemotron-3-Super-120B NVFP4](docs/models/nemotron-3-super.md)** · **`118.1 code` · `190.0` C=4 tok/s** *(SIM)* | <a href="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="165" alt="DeepSeek-V4.1-Flash on sim-5090 (31.8G) + 512G Ultra (TP=1 K=0)"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`98.1 code` · `244.7` C=16 tok/s** *(SIM)*<br><sub><a href="docs/assets/cards/zai-org-glm-5-3-flash-fp8-sim-1-rtx-5090-512g-m5-ultra/card.svg">GLM-5.3-Flash FP8</a> · `61.0 code` · `89.1` C=8 *(SIM)*</sub> | `./hybridafd plan` |
| **[2× RTX 5090 (`64 GiB`)](docs/HARDWARE_MATRIX.md#2x-rtx-5090)** | `./hybridafd plan` | <a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg" width="165" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra"></a><br>**[Nemotron-3-Super-120B NVFP4](docs/models/nemotron-3-super.md)** · **`147.7 code` · `274.2` C=8 tok/s** *(SIM)* | `./hybridafd plan` | — |
| **[1× RTX PRO 6000 (`96 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-pro-6000)** | `./hybridafd plan` | <a href="docs/assets/cards/tencent-hy4-flash-fp8-1-rtx-6000-max-q-128g-m5-max/card.svg"><img src="docs/assets/cards/tencent-hy4-flash-fp8-1-rtx-6000-max-q-128g-m5-max/card.svg" width="165" alt="Hy4-flash on 1× RTX 6000 Max-Q + 128G M5 Max"></a><br>**[Hy4-flash FP8](docs/models/hy4-flash.md)** · **`55.6 code` · `114.8` C=8 tok/s**<br><sub><a href="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg">Qwen4-35B-A3B BF16</a> · `232.5 code DF2` · `333.5` C=8 DF2 *(SIM)*</sub> | <a href="docs/assets/cards/zai-org-glm-5-3-flash-fp8-1-rtx-6000-max-q-512g-m5-ultra/card.svg"><img src="docs/assets/cards/zai-org-glm-5-3-flash-fp8-1-rtx-6000-max-q-512g-m5-ultra/card.svg" width="165" alt="GLM-5.3-Flash on 1× RTX 6000 Max-Q + 512G M5 Ultra"></a><br>**[GLM-5.3-Flash FP8](docs/models/glm-5.3-flash.md)** · **`73.6 code` · `100.6` C=8 tok/s**<br><sub><a href="docs/assets/cards/minimax-m3-nvfp4-rtx-6000-max-q-studio-256-512g/card.svg">MiniMax-M3 NVFP4</a> · `54.9 code` · `85.9` C=8 *(SIM)*</sub> | — |
| **[2× RTX PRO 6000 (`192 GiB`)](docs/HARDWARE_MATRIX.md#2x-rtx-pro-6000)** | `./hybridafd plan` | <a href="docs/assets/cards/minimax-m3-nvfp4-2-rtx-6000-max-q-96g-m5-ultra/card.svg"><img src="docs/assets/cards/minimax-m3-nvfp4-2-rtx-6000-max-q-96g-m5-ultra/card.svg" width="165" alt="MiniMax-M3 on 2× RTX 6000 Max-Q + 96G M5 Ultra"></a><br>**[MiniMax-M3 NVFP4](docs/models/minimax-m3.md)** · **`80.6 code` · `120.6` C=8 tok/s** *(SIM)* | <a href="docs/assets/cards/amazon-ergo-1-1t-55b-active-2-rtx-pro-6000-1-512g-ultra-100gbe/card.svg"><img src="docs/assets/cards/amazon-ergo-1-1t-55b-active-2-rtx-pro-6000-1-512g-ultra-100gbe/card.svg" width="165" alt="Ergo 1.1T on 2× RTX PRO 6000 + 1× 512G Ultra (100GbE)"></a><br>**[Ergo 1.1T MXFP4](docs/models/ergo-1.1t.md)** · **`41.6 code` · `48.7` C=8 tok/s** | <a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="165" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× sim-96G Ultra (25G+ TB5 NIC + TB5 RDMA)"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`167.4 code` · `482.5` C=16 tok/s** *(SIM)*<br><sub><a href="docs/assets/cards/inkling-2-small-nvfp4-2-6000-2-256g-m5u-tb5-rdma/card.svg">Inkling-2-Small NVFP4</a> · `52.7 code` · `63.8` C=8 *(SIM)*</sub> |

<!-- HYBRIDAFD:README_MATRIX:END -->

*Have a different GPU/Mac combination? Solve your exact split offline:* `./hybridafd plan --vram <gpu-gib> --mac-ram <mac-gib> --model auto`

*Looking for additional DeepSeek-V4.1-Flash topologies (Dual 10GbE, TB5 TCP, 2× DGX Spark + 2× Mac, RAM Engram)? See [v0.1.0 Historical Reference →](docs/models/deepseek-v41-flash.md#4c-additional-measured-topologies-v010-historical-reference).*

---

## Supported Models

<!-- HYBRIDAFD:README_MODELS:START -->

| Model | Parameters (Total / Active) | Official Checkpoint & Drafter | Context | Verified Profiles | Model Guide |
|---|---|---|---:|---:|---|
| **[DeepSeek-V4.1-Flash](docs/models/deepseek-v41-flash.md)**<br>[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | `685B` / `37B` active (`40L`, `384` experts, `188.8 GiB` Engram: Host-RAM or Async-NVMe) | `MXFP4` · Adaptive `DSpark-7` | `131K` | `2` hybrid | [**Setup & Profiles →**](docs/models/deepseek-v41-flash.md) |
| **[Qwen4-35B-A3B](docs/models/qwen4-35b.md)**<br>[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [`BF16`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `35B` / `3B` active (`40L` GDN+QSA, `256` experts, unmodified HF weights) | `FP8-B128` & Lossless `BF16` · Official `MTP-1` + opt-in `DFlash2` | `1M` (`2× 1M` / `4× 491K`) | `3` hybrid + `5` `--standalone` | [**Setup & Profiles →**](docs/models/qwen4-35b.md) |
| **[Nemotron-3-Super-120B](docs/models/nemotron-3-super.md)**<br>[`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) | `120B` / `12B` active (`88L` Mamba-2+GQA+LatentMoE, `512` experts) | `NVFP4` · Bundled **Native MTP** | `45K` (`1M` native) | `2` hybrid + `2` `--standalone` | [**Setup & Profiles →**](docs/models/nemotron-3-super.md) |
| **[MiniMax-M3](docs/models/minimax-m3.md)**<br>[`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) | `456B` / `15B` active (`60L`, `128` experts, `232.9 GiB` NVFP4) | `NVFP4` · `6L` `MiniMax-M3-DSpark` | `32K` | `2` hybrid + `1` `--standalone` | [**Setup & Profiles →**](docs/models/minimax-m3.md) |
| **[Ergo 1.1T](docs/models/ergo-1.1t.md)**<br>[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) | `1.1T` / `55B` active (`64L`, `256` experts, `583.0 GiB` MXFP4) | `MXFP4` · `5L` `Ergo-dspark` | `131K–1M` | `2` hybrid | [**Setup & Profiles →**](docs/models/ergo-1.1t.md) |
| **[Inkling-2 (Small & Mini)](docs/models/inkling2-small.md)**<br>[`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) · [`Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `512B` / `15B` Small (`48L`, `366.5 GiB`) · `34B` / `4.2B` Mini (`24L`, `18.8 GiB`) | `NVFP4 + MXFP8` · `5L`/`3L` `DSpark` | `262K–1M` | `4` hybrid + `2` `--standalone` | [**Setup & Profiles →**](docs/models/inkling2-small.md) |
| **[Hy4-flash](docs/models/hy4-flash.md)**<br>[`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8) | `267.4B` / `14.0B` active (`42L` LatentMoE, `61.5 GiB` FP8 / `118.0 GiB` BF16-equiv Engram) | `FP8-B128` · `5L` `DFly2` | `40K` (`131K` native) | `2` hybrid | [**Setup & Profiles →**](docs/models/hy4-flash.md) |
| **[GLM-5.3-Flash](docs/models/glm-5.3-flash.md)**<br>[`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) | `340B` / `15B` active (`45L`, `288` experts, unmodified HF FP8) | `FP8-B128` · `5L` `DFlash2` | `40K` (`131K` native) | `2` hybrid | [**Setup & Profiles →**](docs/models/glm-5.3-flash.md) |

<!-- HYBRIDAFD:README_MODELS:END -->

*Every verified `v0.4.0` profile enforces exact `0-ULP` Metal parity, 0 MB macOS swap growth (`0.00 MB` Δswap), and roofline verification on NVIDIA Blackwell (`sm_120` RTX; `sm_121` DGX Spark binaries also ship without a `v0.4.0`-certified profile) and Apple Silicon Macs (Metal 4).*

---

## Featured Hardware Profiles

Representative verified setups — all running **lossless BF16 TCP wire**, **SHA-256 bit-exact speculative decoding**, and **0 MB macOS swap growth (`0.00 MB` Δswap)**. Click any card for the full SVG summary.

<!-- HYBRIDAFD:README_FEATURED:START -->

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
<strong>2× RTX PRO 6000 + 2× sim-96G Ultra (25G+ TB5 NIC + TB5 RDMA) · DeepSeek-V4.1-Flash (685B)</strong><br>
<em><code>Wired TCP</code> · <code>K=22</code> · <code>186.3 / 61.7 GiB/Mac</code></em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>167.4 / 202.5 / 101.3 tok/s</strong> Code/Math/Prose (<code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>482.5 tok/s</strong> (<code>C=16</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>8,223</strong> / <strong>12,174 tok/s</strong> (<code>0.02s</code> / <code>0.06s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="400" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× sim-96G Ultra (25G+ TB5 NIC + TB5 RDMA) card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-sim-rtx-5090-96g-ultra-bf16-fp8-k-8-sandwich/fabric.svg" width="100%" alt="Qwen4-35B-A3B on sim-RTX 5090 + 96G+ Ultra (BF16+FP8 K=8 Sandwich)"><br>
<strong>sim-RTX 5090 + 96G+ Ultra (BF16+FP8 K=8 Sandwich) · Qwen4-35B-A3B (BF16+FP8)</strong><br>
<em><code>Wired TCP</code> · <code>K=8</code> · <code>30.9 / 24.2 GiB Mac</code></em> · <a href="benchmarks/receipts/qwen4_35b_bf16_fp8_knapsack_k8_sim5090_sim96g_m5ultra.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>204.4 / 201.1 / 104.0 tok/s</strong> Code/Math/Prose (Adaptive DFlash2 · <code>121.5</code> MTP-1 code · <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>283.2 tok/s</strong> (<code>C=8 DFlash2</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>5,198</strong> / <strong>6,392 tok/s</strong> (<code>0.05s</code> / <code>0.09s</code> MTP-1 warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-sim-rtx-5090-96g-ultra-bf16-fp8-k-8-sandwich/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-sim-rtx-5090-96g-ultra-bf16-fp8-k-8-sandwich/card.svg" width="400" alt="Qwen4-35B-A3B on sim-RTX 5090 + 96G+ Ultra (BF16+FP8 K=8 Sandwich) card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/fabric.svg" width="100%" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro"><br>
<strong>SIM 5090 + 48G M4 Pro · Qwen4-35B-A3B (FP8)</strong><br>
<em><code>Wired TCP</code> · <code>K=21</code> · <code>31.2 / 14.5 GiB Mac</code></em> · <a href="benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>133.8 / 140.0 / 79.4 tok/s</strong> Code/Math/Prose (Adaptive DFlash2 · <code>100.0</code> MTP-1 code · <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>163.1 tok/s</strong> (<code>C=8 MTP-1</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>1,170</strong> / <strong>1,243 tok/s</strong> (<code>0.06s</code> / <code>0.15s</code> MTP-1 warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="400" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/fabric.svg" width="100%" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra"><br>
<strong>SIM 2×5090 + 96G M5 Ultra · Nemotron-3-Super-120B (NVFP4)</strong><br>
<em><code>Wired TCP</code> · <code>asym K0=33/K1=61</code> · <code>63.3 / 19.8 GiB Mac</code></em> · <a href="benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>147.7 / 147.8 / 123.9 tok/s</strong> Code/Math/Prose (<code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>274.2 tok/s</strong> (<code>C=8</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>2,187</strong> / <strong>2,209 tok/s</strong> (<code>0.03s</code> / <code>0.05s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg" width="400" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra card"></a></td>
</tr>
</tbody>
</table>

> **All 29 verified hybrid + standalone profiles** are indexed in [**`docs/HARDWARE_MATRIX.md`**](docs/HARDWARE_MATRIX.md), [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md), and each model guide. For `25G+ TB5 NIC` / `25GbE+` Mac + Linux fabric tuning (`./hybridafd tune --check-fabric`), see [**`docs/HIGH_SPEED_FABRIC.md`**](docs/HIGH_SPEED_FABRIC.md).

<!-- HYBRIDAFD:README_FEATURED:END -->

<!-- HYBRIDAFD:QWEN4_V020:START -->
### Single-Machine Standalone Mode (`--standalone`)

When a model already fits on a single host, `./hybridafd serve --standalone` runs the exact same CUDA Graphs / Metal 4 NAX + growing paged KV engine locally with zero conversion on unmodified official Hugging Face checkpoints (`0.00 MB` Δswap, `100%` SHA-256 bit-exact):

| Standalone Host (`--standalone`) | Model & Weights | C=1 Code / Math / Prose (`DFlash2`) | Peak Batch | 32K Cold (`MTP-1`) | 32K Warm (`MTP-1`) | Memory (`MTP-1`) |
|---|---|---:|---:|---:|---:|---|
| **[1× RTX PRO 6000 (`96 GiB`)](benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **375.7** / `414.4` / `196.8` *(MTP `260.3` code)* | **507.7** (`C=8` DF2) | **15,136 tok/s** | `0.047s` *(DF2 `0.039s`)* | `54.99 GiB` VRAM |
| **[1× RTX PRO 6000 (`96 GiB`)](benchmarks/baselines/standalone_rtx6000_96g_qwen4_bf16_fp8_k8.json)** | Qwen4-35B **BF16+FP8 `K=8`** | **357.7** / `388.4` / `191.0` *(MTP `239.1` code)* | **506.8** (`C=8` DF2) | **15,234 tok/s** | `0.049s` *(DF2 `0.042s`)* | `61.58 GiB` VRAM |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **187.5** / `197.3` / `110.9` *(MTP `139.3` code)* | **226.5** (`C=8` DF2) | **9,095 tok/s** | `0.096s` *(DF2 `0.090s`)* | `78.55 GiB` wired |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json)** | Qwen4-35B **BF16** | **159.2** / `142.9` / `91.1` *(MTP `123.9` code)* | **218.1** (`C=8` DF2) | **9,830 tok/s** | `0.099s` *(DF2 `0.094s`)* | `109.29 GiB` wired |
| **[128 GB M5 Max](benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json)**\* | Qwen4-35B **FP8** | **126.6** / `129.4` / `72.0` *(MTP `100.7` code)* | **175.8** (`C=8` MTP) | **3,397 tok/s** | `0.108s` *(DF2 `0.114s`)* | `54.58 GiB` wired |

*\*Primary default is official bundled `MTP-1`; opt-in `DFlash2` (`--drafter`) is verified `7/7` per-prompt SHA-256 bit-exact on every row (`opt_in_drafter.c1.prompts`). `1× RTX PRO 6000` `BF16+FP8 K=8` keeps layers `0–7` in lossless official `BF16` alongside `32` official `FP8-B128` layers (`59.98 GiB` DFlash2 / `61.58 GiB` MTP-1 peak VRAM at `8× 40K`). `128 GB M5 Max` uses async NVMe PLE offload (`8× 40K` primary `54.58 GiB` Metal wired peak, `4× 40K` DFlash2 `46.01 GiB` Metal wired peak, `0.00 MB` swap). Additional standalone baselines for `Nemotron-3-Super-120B`, `MiniMax-M3`, and `Inkling-2-Mini` (`10` total) — plus hybrid vs. standalone speedups and Stage 2 accuracy evaluations — are indexed in [Benchmarks & Receipts](docs/BENCHMARKS.md) and the [Qwen4-35B-A3B Guide](docs/models/qwen4-35b.md).*
<!-- HYBRIDAFD:QWEN4_V020:END -->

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

Add `--json` to inspect the selected placement, rejected alternatives and the evidence behind each prediction. Use `--all-quants` to compare quantizations that fit the same machines. The static planner reads these decisions from the release build. It keeps single-request speed, batch throughput and time to process a long prompt separate.

If you have local evaluation results, `./hybridafd plan --fidelity-report report.json --speed-metric c8_agg_tok_s` compares model divergence with eight-request throughput. Use `./hybridafd plan --finalists finalists.json` to inspect paired comparisons and the reference repeat. Both commands work offline.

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

<!-- HYBRIDAFD:QWEN4_V020:START -->
*For `Qwen4-35B-A3B`, both Mac and Linux load unmodified official Hugging Face checkpoints (`Qwen/Qwen4-35B-A3B` or `Qwen/Qwen4-35B-A3B-FP8`) directly with zero conversion — see [`docs/models/qwen4-35b.md`](docs/models/qwen4-35b.md).*
<!-- HYBRIDAFD:QWEN4_V020:END -->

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

<!-- HYBRIDAFD:QWEN4_V020:START -->
**Single-Machine `--standalone` (1× Mac or 1× CUDA GPU, no second host):**
```bash
# Run Qwen4-35B-A3B BF16 on a single Apple Silicon Mac (128 GB+) or Blackwell GPU (80 GiB+)
./hybridafd serve --model qwen4-35b-bf16 --weights ./Qwen4-35B-A3B --standalone

# Optional: download and enable third-party RadixArk DFlash2 drafter (pinned SHA-256 verified)
./hybridafd download --model qwen4-35b-bf16 --role drafter --drafter-id dflash2 --dir ./Qwen4-35B-A3B-Dflash2
./hybridafd serve --model qwen4-35b-bf16 --weights ./Qwen4-35B-A3B --standalone --drafter ./Qwen4-35B-A3B-Dflash2
```
<!-- HYBRIDAFD:QWEN4_V020:END -->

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

Press `g` to switch between the live display and a breakdown of the time spent on each request. You can also open a saved benchmark directly in the timing view.

```sh
./hybridafd monitor --tab gate5 --replay benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json --once
```

The view shows which work overlaps, how much time is exposed on the request path and the evidence for the largest bottleneck. The schedule estimate is informational. A draft speedup requires a matched undrafted control at the selected concurrency. Missing evidence stays unavailable.

To follow an evaluation, point the monitor at the JSONL file written with `--progress-jsonl`. Press `p` to pause, `?` for keys and `q` to quit. Use `--eval -` to read from standard input. The reader works offline.

```sh
./hybridafd monitor --eval progress.jsonl
./hybridafd monitor --eval progress.jsonl --once --json
```

An inconclusive quality result means the measurements cannot yet establish that the chosen quality margin holds. Check the paired interval and reference repeat before choosing a faster configuration.

---

## Exactness, Offline Operation & Security Defaults

- **100% Offline After Weight Download:** Zero telemetry, analytics, or update pings across the CLI, Metal worker, CUDA coordinator, and monitor.
- **Exact Parity Scope:** All TCP transfers carry lossless raw BF16 activations. Every published receipt is verified SHA-256 bit-exact comparing **speculative decoding `ON == OFF`** on the same engine and `K` split (`7/7` prompts), plus identical-prompt **`cold == warm`** prefix-cache exactness. *(Cross-device CUDA↔Metal reduction order and changing `K`/`TP` can differ at ULP level on near-tie greedy tokens vs. a single-machine run.)*
- **Authenticated by Default:** `./hybridafd serve` binds `127.0.0.1:28130` by default and requires `--api-key` / `HYBRIDAFD_API_KEY` for non-loopback binds; `./hybridafd worker` requires a shared `AFD_OP_HELLO` token (`HYBRIDAFD_TOKEN`) on non-loopback binds and supports `--allow-peer <gpu-ip>` (see [`SECURITY.md`](SECURITY.md)).

---

### Experimental remote expert precision

By default the worker must match the coordinator's expert format. To opt in, supply the full indexed checkpoints with their original tokenizer, use one authenticated Mac worker with `--direct-hf`, and run the coordinator with `--remote-quant`. The native equivalent is `AFD_REMOTE_QUANT`. Keep the worker probe enabled.

| CUDA model | Mac worker selection | Coordinator option |
| --- | --- | --- |
| `qwen4-35b-bf16` | `--model qwen4-35b-fp8` | `--remote-quant fp8` |
| `qwen4-35b-fp8` | `--model qwen4-35b-bf16` | `--remote-quant bf16` |
| `glm-5.3-flash-fp8` | `--model glm-5.3-flash-fp8 --remote-quant nvfp4` with the ModelOpt NVFP4 checkpoint | `--remote-quant nvfp4` |

Before inference each lane checks the model dimensions, physical layer coverage, quantization format and revision, and routing convention. Tokenizer and ordered router digests must match, including GLM correction biases. The wire carries lossless BF16 activations with prescaled routing weights. Inspect `local_quant`, `remote_quant`, `dual_quant` and `experimental` in `/afd_stats`.

For a fixed checkpoint pair and layer split, repeated runs must produce identical output hashes across draft, cache and offload settings. Compare different quantizations using distribution fidelity and task scores. Matching identity metadata cannot establish cross-quant output equality.

---

## Documentation & License

- **[Hardware Matrix](docs/HARDWARE_MATRIX.md)** — Full GPU × Mac lookup table and every verified profile grouped by GPU.
- **[DeepSeek-V4.1-Flash Model Guide](docs/models/deepseek-v41-flash.md)** — Architecture, shard prep, certified profiles with SVG cards, copy-paste launch commands, and parity matrix.
<!-- HYBRIDAFD:QWEN4_V020:START -->
- **[Qwen4-35B-A3B Model Guide](docs/models/qwen4-35b.md)** — Official `FP8-B128` & lossless `BF16` direct-HF setup, split profiles + `--standalone` baseline, opt-in `DFlash2`, and parity matrix.
<!-- HYBRIDAFD:QWEN4_V020:END -->
- **[Nemotron-3-Super-120B Model Guide](docs/models/nemotron-3-super.md)** — `NVFP4` LatentMoE + Native MTP drafter, asym-TP2 setup, split profiles + `--standalone` baseline.
- **[MiniMax-M3 Model Guide](docs/models/minimax-m3.md)** — `NVFP4` MoE + `6L` DSpark + growing paged KV, split profiles + `--standalone` baseline.
- **[Ergo 1.1T Model Guide](docs/models/ergo-1.1t.md)** — `1.1T` `MXFP4` + `Ergo-dspark`, single-Mac `K=16` & dual-Mac `EP=2` `TB5 RDMA` `1M`-context profiles.
- **[Inkling-2-Small](docs/models/inkling2-small.md) & [Inkling-2-Mini](docs/models/inkling2-mini.md) Model Guides** — `NVFP4 + MXFP8` + `5L`/`3L` `DSpark`, `262K–1M` context profiles + `--standalone` baselines.
- **[Hy4-flash Model Guide](docs/models/hy4-flash.md)** — Official `FP8-B128` + NVMe Engram + `DFly2` direct-HF setup and certified profiles.
- **[GLM-5.3-Flash Model Guide](docs/models/glm-5.3-flash.md)** — Official `FP8-B128` + `DFlash2` direct-HF setup and certified profiles.
- **[Benchmarks & Receipts](docs/BENCHMARKS.md)** · **[High-Speed Fabric](docs/HIGH_SPEED_FABRIC.md)** · **[Architecture](docs/ARCHITECTURE.md)** · **[Hardware & Networking](docs/HARDWARE_AND_NETWORKING.md)** · **[Versioning](docs/VERSIONING.md)**
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md) · [License (Apache-2.0)](LICENSE) · [Notice](NOTICE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
