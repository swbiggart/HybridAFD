# HybridAFD (`v0.2.2`)

[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Follow on X](https://img.shields.io/badge/Follow_on_X-@woolsey-000000?logo=x&logoColor=white)](https://x.com/woolsey)

**Attention-FFN Disaggregation across NVIDIA Blackwell GPUs and Apple Silicon over standard TCP.**

HybridAFD keeps latency-critical attention, KV cache, shared experts, embeddings, and prefix layers `L0..K-1` on a Linux NVIDIA Blackwell GPU (`RTX PRO 6000`, `RTX 5090`, or `DGX Spark GB10`), while offloading remote routed Mixture-of-Experts layers `L_K..L_N` to an Apple Silicon Mac's unified memory (`48 GB`–`512 GB`) running custom Metal 4 / NAX kernels — unlocking frontier models that OOM either machine alone and accelerating long-context / batch throughput over standalone Macs with 0 MB macOS swap growth (`0.00 MB` Δswap).

<p align="center">
  <a href="#hybridafd-monitor"><img src="docs/assets/monitor-hero.svg" width="100%" alt="HybridAFD monitor — 2× RTX PRO 6000 + 2× M5 Ultra EP=2 TB5 RDMA Overlap Waterfall TUI"></a><br>
  <em><a href="#hybridafd-monitor">HybridAFD Overlap Waterfall terminal monitor (<code>./hybridafd monitor --replay</code>)</a></em>
</p>

---

## Hardware Matrix

Pick your GPU row and **Single Mac (`1×`)** or **Dual Mac (`2×`, `EP=2`)** column, or see every verified profile in the **[Full Hardware Matrix →](docs/HARDWARE_MATRIX.md)**.


| GPU Host | `1×` Mac (`48–64 GB`) | `1×` Mac (`96–128 GB`) | `1×` Mac Studio (`256–512 GB`) | `2×` Mac Studio (`96+ GB` ea, `EP=2`) |
|---|---|---|---|---|
| **[1× RTX 5090 (`32 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-5090)** | <a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="165" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro"></a><br>**[Qwen4-35B-A3B FP8](docs/models/qwen4-35b.md)** · **`124.7 C=1 DF2` · `139.0` C=8 DF2 tok/s** *(SIM)* (`105.7` MTP-1) | <a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg" width="165" alt="Qwen4-35B-A3B on SIM 5090 + 128G Max"></a><br>**[Qwen4-35B-A3B FP8](docs/models/qwen4-35b.md)** · **`150.6 C=1 DF2` · `197.9` C=8 DF2 tok/s** *(SIM)* (`104.5` MTP-1)<br><sub><a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-5090-96g-m5-ultra/card.svg">Nemotron-3-Super-120B NVFP4</a> · `110.2 C=1` · `156.1` C=4 *(SIM)*</sub> | <a href="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="165" alt="DeepSeek-V4.1-Flash on sim-5090 (31.8G) + 512G Ultra (TP=1 K=0)"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`85.1 C=1` · `206.8` C=16 tok/s** *(SIM)*<br><sub><a href="docs/assets/cards/inkling-2-small-nvfp4-sim-5090-512g-m5-ultra/card.svg">Inkling-2-Small (NVFP4 + 8L MXFP8 + 5L MTP, 1M Context) NVFP4</a> · `37.0 C=1` · `42.4` C=8 *(SIM)*</sub> | `./hybridafd plan` |
| **[2× RTX 5090 (`64 GiB`)](docs/HARDWARE_MATRIX.md#2x-rtx-5090)** | `./hybridafd plan` | <a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg" width="165" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra"></a><br>**[Nemotron-3-Super-120B NVFP4](docs/models/nemotron-3-super.md)** · **`137.3 C=1` · `265.6` C=8 tok/s** *(SIM)* | `./hybridafd plan` | — |
| **[1× RTX PRO 6000 (`96 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-pro-6000)** | `./hybridafd plan` | <a href="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="165" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC)"></a><br>**[Qwen4-35B-A3B BF16](docs/models/qwen4-35b.md)** · **`172.7 C=1 DF2` · `248.9` C=8 DF2 tok/s** *(SIM)* (`124.3` MTP-1)<br><sub><a href="docs/assets/cards/inkling-2-mini-nvfp4-1-6000-96g-m5-ultra-1m-2/card.svg">Inkling-2-Mini (NVFP4 3-Pass Looped + 3L MTP, 1M Context) NVFP4</a> · `92.8 C=1` · `121.6` C=8</sub> | <a href="docs/assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg" width="165" alt="DeepSeek-V4.1-Flash on 1× RTX 6000 + 256+ GB Ultra (K=10, NVMe)"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`100.4 C=1` · `234.1` C=16 tok/s** *(SIM)*<br><sub><a href="docs/assets/cards/minimax-m3-nvfp4-rtx-6000-max-q-studio-256-512g/card.svg">MiniMax-M3 NVFP4</a> · `49.3 C=1` · `55.8` C=8</sub> | <a href="docs/assets/cards/inkling-2-small-nvfp4-2-6000-2-256g-m5u-tb5-rdma/card.svg"><img src="docs/assets/cards/inkling-2-small-nvfp4-2-6000-2-256g-m5u-tb5-rdma/card.svg" width="165" alt="Inkling-2-Small (NVFP4 + 8L MXFP8 + 5L MTP, 1M Context) on 2× 6000 + 2× 256G M5U (TB5 RDMA)"></a><br>**[Inkling-2-Small (NVFP4 + 8L MXFP8 + 5L MTP, 1M Context) NVFP4](docs/HARDWARE_MATRIX.md#1x-rtx-pro-6000)** · **`45.8 C=1` · `62.4` C=8 tok/s** *(SIM)* |
| **[2× RTX PRO 6000 (`192 GiB`)](docs/HARDWARE_MATRIX.md#2x-rtx-pro-6000)** | `./hybridafd plan` | <a href="docs/assets/cards/minimax-m3-nvfp4-2-rtx-6000-max-q-96g-m5-ultra/card.svg"><img src="docs/assets/cards/minimax-m3-nvfp4-2-rtx-6000-max-q-96g-m5-ultra/card.svg" width="165" alt="MiniMax-M3 on 2× RTX 6000 Max-Q + 96G M5 Ultra"></a><br>**[MiniMax-M3 NVFP4](docs/models/minimax-m3.md)** · **`75.7 C=1` · `86.0` C=8 tok/s** | <a href="docs/assets/cards/amazon-ergo-1-1t-55b-active-2-rtx-pro-6000-1-512g-ultra-100gbe/card.svg"><img src="docs/assets/cards/amazon-ergo-1-1t-55b-active-2-rtx-pro-6000-1-512g-ultra-100gbe/card.svg" width="165" alt="Amazon Ergo (1.1T / 55B Active MXFP4 + Ergo-dspark) on 2× RTX PRO 6000 + 1× 512G Ultra (100GbE)"></a><br>**[Amazon Ergo (1.1T / 55B Active MXFP4 + Ergo-dspark) 685B](docs/HARDWARE_MATRIX.md#2x-rtx-pro-6000)** · **`32.4 C=1` · `48.6` C=8 tok/s** | <a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="165" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× 512G Ultra (25G+ TB5 NIC + TB5 RDMA)"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`147.7 C=1` · `392.7` C=16 tok/s**<br><sub><a href="docs/assets/cards/amazon-ergo-1-1t-55b-active-2-rtx-pro-6000-2-512g-ultra-100gbe-4-tb5-rdma/card.svg">Amazon Ergo (1.1T / 55B Active MXFP4 + Ergo-dspark) 685B</a> · `39.2 C=1` · `73.5` C=8</sub> |


*Have a different GPU/Mac combination? Solve your exact split offline:* `./hybridafd plan --vram <gpu-gib> --mac-ram <mac-gib> --model auto`

*Looking for additional DeepSeek-V4.1-Flash topologies (Dual 10GbE, TB5 TCP, 2× DGX Spark + 2× Mac, RAM Engram)? See [v0.1.0 Historical Reference →](docs/models/deepseek-v41-flash.md#4b-additional-measured-topologies-v010-historical-reference).*

---

## Supported Models


| Model | Parameters (Total / Active) | Official Checkpoint & Drafter | Context | Verified Profiles | Model Guide |
|---|---|---|---:|---:|---|
| **[DeepSeek-V4.1-Flash](docs/models/deepseek-v41-flash.md)**<br>[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | `685B` / `37B` active (`40L`, `384` experts, `188.8 GiB` Async-NVMe Engram) | `MXFP4` · Adaptive `DSpark-7` | `131K` | `3` hybrid | [**Setup & Profiles →**](docs/models/deepseek-v41-flash.md) |
| **[Qwen4-35B-A3B](docs/models/qwen4-35b.md)**<br>[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [`BF16`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `35B` / `3B` active (`40L` GDN+QSA, `256` experts, unmodified HF weights) | `FP8-B128` & Lossless `BF16` · Official `MTP-1` + opt-in `DFlash2` | `1M` (`2× 1M` / `4× 480K`) | `3` hybrid + `4` `--standalone` | [**Setup & Profiles →**](docs/models/qwen4-35b.md) |
| **[Nemotron-3-Super-120B](docs/models/nemotron-3-super.md)**<br>[`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) | `120B` / `12B` active (`88L` Mamba-2+GQA+LatentMoE, `512` experts) | `NVFP4` · Bundled **Native MTP** | `131K–262K` | `2` hybrid + `2` `--standalone` | [**Setup & Profiles →**](docs/models/nemotron-3-super.md) |
| **[MiniMax-M3](docs/models/minimax-m3.md)**<br>[`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) | `232.9 GiB` (`62L`, `256` experts, non-paged BF16 KV) | `NVFP4` · Exact + Copy-Rewrite (`B=32`) | `32K` | `2` hybrid + `1` `--standalone` | [**Setup & Profiles →**](docs/models/minimax-m3.md) |


*Every verified profile enforces exact `0-ULP` Metal parity, 0 MB macOS swap growth (`0.00 MB` Δswap), and roofline verification on NVIDIA Blackwell (`sm_120` RTX + `sm_121` DGX Spark) and Apple Silicon Macs (Metal 4).*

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
<img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/fabric.svg" width="100%" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× 512G Ultra (25G+ TB5 NIC + TB5 RDMA)"><br>
<strong>2× RTX PRO 6000 Max-Q (192 GiB) + 2× 512 GB M5 Ultra (ConnectX-5 over TB5 PCIe + 4× TB5 RDMA EP=2, Async-NVMe) · DeepSeek-V4.1-Flash (685B)</strong><br>
<em><code>25G+ TB5 NIC: ConnectX-5 over Thunderbolt 5 PCIe (macOS AppleEthernetMLX5 DriverKit, MTU 2034, ~21–28.5 Gb/s sustained TCP, RTX ↔ Mac Rank 0) · 4× Thunderbolt 5 RDMA (320 Gb/s aggregate UC RDMA, Mac Rank 0 ↔ Mac Rank 1, EP=2)</code> · <code>K=22</code> · <code>186.1 / 61.2 GiB/Mac</code></em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>147.66 tok/s</strong> (<code>61.11</code> live OFF, <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>392.7 tok/s</strong> (<code>C=16</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>7,707</strong> / <strong>11,645 tok/s</strong> (<code>0.02s</code> / <code>0.07s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="400" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× 512G Ultra (25G+ TB5 NIC + TB5 RDMA) card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/fabric.svg" width="100%" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC)"><br>
<strong>1× RTX PRO 6000 Max-Q (96 GiB) + sim-96 GB M5 Ultra (ConnectX-5 over TB5 PCIe, ~21–28.5 Gb/s TCP) · Qwen4-35B-A3B (BF16)</strong><br>
<em><code>25G+ TB5 NIC: ConnectX-5 over Thunderbolt 5 PCIe (macOS AppleEthernetMLX5 DriverKit, MTU 2034, ~21–28.5 Gb/s sustained TCP)</code> · <code>K=20</code> · <code>92.6 / 30.2 GiB Mac</code></em> · <a href="benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>172.66 tok/s</strong> opt-in Adaptive DFlash2 (<code>124.34</code> MTP-1 · <code>80.02</code> live OFF · <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>248.9 tok/s</strong> (<code>C=8 DFlash2</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>4,017</strong> / <strong>5,088 tok/s</strong> (<code>0.08s</code> / <code>0.17s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="400" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC) card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/fabric.svg" width="100%" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro"><br>
<strong>SIM 1× RTX 5090 (31.8 GiB) + 48 GB M4 Pro (2.5 GbE) · Qwen4-35B-A3B (FP8)</strong><br>
<em><code>2.5 GbE Wired TCP (MTU 1500)</code> · <code>K=21</code> · <code>31.6 / 14.5 GiB Mac</code></em> · <a href="benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>124.70 tok/s</strong> opt-in Adaptive DFlash2 (<code>105.66</code> MTP-1 · <code>75.80</code> live OFF · <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>139.0 tok/s</strong> (<code>C=8 DFlash2</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>1,075</strong> / <strong>1,176 tok/s</strong> (<code>0.07s</code> / <code>0.16s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="400" alt="Qwen4-35B-A3B on SIM 5090 + 48G M4 Pro card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/fabric.svg" width="100%" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra"><br>
<strong>SIM 2× RTX 5090 Asym-TP2 (63.6 GiB CAP) + sim-96 GB M5 Ultra (78 GiB cap) · Nemotron-3-Super-120B (NVFP4)</strong><br>
<em><code>PCIe Gen5 x16 NCCL (TP=2) · 25G+ TB5 NIC: ConnectX-5 over Thunderbolt 5 PCIe (macOS AppleEthernetMLX5 DriverKit, MTU 2034)</code> · <code>K=33</code> · <code>63.3 / 19.8 GiB Mac</code></em> · <a href="benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json">Receipt JSON</a>
<ul>
<li><strong>C=1 &amp; Batch:</strong> <strong>137.31 tok/s</strong> (<code>67.71</code> live OFF, <code>7/7</code> exact) · <strong>Peak Batch:</strong> <strong>265.6 tok/s</strong> (<code>C=8</code> wall)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>2,178</strong> / <strong>2,184 tok/s</strong> (<code>0.03s</code> / <code>0.06s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg"><img src="docs/assets/cards/nemotron-3-super-120b-a12b-nvfp4-sim-2-5090-96g-m5-ultra/card.svg" width="400" alt="Nemotron-3-Super-120B on SIM 2×5090 + 96G M5 Ultra card"></a></td>
</tr>
</tbody>
</table>

> **All 23 verified hybrid + standalone profiles** are indexed in [**`docs/HARDWARE_MATRIX.md`**](docs/HARDWARE_MATRIX.md), [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md), and each model guide. For `25G+ TB5 NIC` / `25GbE+` Mac + Linux fabric tuning (`./hybridafd tune --check-fabric`), see [**`docs/HIGH_SPEED_FABRIC.md`**](docs/HIGH_SPEED_FABRIC.md).


### Single-Machine Standalone Mode (`--standalone`)

When a model already fits on a single host, `./hybridafd serve --standalone` runs the exact same CUDA Graphs / Metal 4 NAX + Adaptive `DFlash2` engine locally with zero conversion on unmodified official Hugging Face checkpoints (`0.00 MB` Δswap, `100%` SHA-256 bit-exact):

| Standalone Host (`--standalone`) | Model & Weights | C=1 Decode (`DFlash2` / `MTP-1` / `OFF`) | Peak Batch | 32K Cold Prefill | Warm TTFT | Memory |
|---|---|---:|---:|---:|---:|---|
| **[1× RTX PRO 6000 (`96 GiB`)](benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **350.1** / `252.4` / `180.5` | **390.5** (`C=4 DF2`) | **18,506 tok/s** | `0.043s` | `63.1 GiB` VRAM |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json)** | Qwen4-35B **BF16** | **142.4** / `118.8` / `86.5` | **170.7** (`C=8 DF2`) | **10,243 tok/s** | `0.099s` | `115.2 GiB` Mac |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **174.4** / `140.7` / `109.9` | **191.8** (`C=8 DF2`) | **9,242 tok/s** | `0.097s` | `83.1 GiB` Mac |
| **[128 GB M5 Max](benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **123.6** / `99.1` / `74.1` | **122.4** (`C=4 MTP-1`) | **4,340 tok/s** | `0.106s` | `44.7 GiB` Mac |

*Want to see when adding a GPU via HybridAFD beats standalone Mac (faster `DFlash2` decode & batch, `2× 1M` context, `3–4×` less Mac RAM) vs. when standalone Mac wins on cold prefill? See the [Qwen4-35B-A3B Guide](docs/models/qwen4-35b.md).*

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
./hybridafd plan --vram 96 --gpus 1 --mac-ram 256 --model deepseek-v41-flash --engram-offload nvme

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
# DeepSeek-V4.1-Flash example (role-specific shards for K=20):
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
./hybridafd download --model qwen4-35b-bf16 --role drafter --drafter dflash2 --dir ./Qwen4-35B-A3B-Dflash2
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
- **[MiniMax-M3 Model Guide](docs/models/minimax-m3.md)** — `NVFP4` MoE setup, split profiles unlocking `128 GB` / `256 GB` Macs + `--standalone` baseline.
- **[Benchmarks & Receipts](docs/BENCHMARKS.md)** · **[High-Speed Fabric](docs/HIGH_SPEED_FABRIC.md)** · **[Architecture](docs/ARCHITECTURE.md)** · **[Hardware & Networking](docs/HARDWARE_AND_NETWORKING.md)** · **[Versioning](docs/VERSIONING.md)**
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md) · [License (Apache-2.0)](LICENSE) · [Notice](NOTICE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
