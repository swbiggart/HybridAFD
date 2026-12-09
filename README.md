# HybridAFD (`v0.2.1`)

[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Follow on X](https://img.shields.io/badge/Follow_on_X-@woolsey-000000?logo=x&logoColor=white)](https://x.com/woolsey)

**Attention-FFN Disaggregation across NVIDIA Blackwell GPUs and Apple Silicon over standard TCP.**

HybridAFD keeps latency-critical attention, KV cache, shared experts, embeddings, and prefix layers `L0..K-1` on a Linux NVIDIA Blackwell GPU (`RTX PRO 6000`, `RTX 5090`, or `DGX Spark GB10`), while offloading remote routed Mixture-of-Experts layers `L_K..L_N` to an Apple Silicon Mac's unified memory (`64 GB`–`512 GB`) running custom Metal 4 / NAX kernels — unlocking frontier models that OOM either machine alone and accelerating long-context / batch throughput over standalone Macs with 0 MB macOS swap growth (`0.00 MB` Δswap).

<p align="center">
  <a href="#hybridafd-monitor"><img src="docs/assets/monitor-hero.svg" width="100%" alt="HybridAFD monitor — 2× RTX PRO 6000 + 2× M5 Ultra EP=2 TB5 RDMA Overlap Waterfall TUI"></a><br>
  <em><a href="#hybridafd-monitor">HybridAFD Overlap Waterfall terminal monitor (<code>./hybridafd monitor --replay</code>)</a></em>
</p>

---

## Hardware Matrix

Pick your GPU row and **Single Mac (`1×`)** or **Dual Mac (`2×`, `EP=2`)** column, or see every receipt in the **[Full Hardware Matrix →](docs/HARDWARE_MATRIX.md)**.

| GPU Host | `1×` Mac (`96–128 GB`) | `1×` Mac Studio (`256–512 GB`) | `2×` Mac Studio (`96+ GB` ea, `EP=2`) |
|---|---|---|---|
| **[1× RTX 5090 (`32 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-5090)** | <a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg" width="165" alt="Qwen4 FP8 on SIM 1x RTX 5090 + 128G M5 Max"></a><br>**[Qwen4-35B FP8](docs/models/qwen4-35b.md)** · **`143.8` C=1 DF2 · `177.0` C=8 DF2 tok/s** *(SIM; `95.7` MTP-1, `14.5 GiB` Mac)*<br><sub><a href="docs/assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg">Qwen4-35B BF16</a> · `128.1` C=1 DF2 · `165.8` C=4 MTP-1 (`103.6` MTP-1)</sub> | <a href="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="165" alt="DS41 685B on SIM 1x RTX 5090 + 512G M5 Ultra"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`81.7` C=1 · `202.8` C=16 tok/s** *(SIM)* | `./hybridafd plan` |
| **[1× RTX PRO 6000 (`96 GiB`)](docs/HARDWARE_MATRIX.md#1x-rtx-pro-6000)** | <a href="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="165" alt="Qwen4 BF16 on 1x RTX PRO 6000 + sim-96G M5 Ultra 25G+ TB5 NIC"></a><br>**[Qwen4-35B BF16](docs/models/qwen4-35b.md)** · **`158.8` C=1 DF2 · `240.2` C=4 DF2 tok/s** *(25G+ TB5 NIC, SIM 96G, 4× 480K)*<br><sub><a href="docs/assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg">10GbE 2× 1M</a> · `156.4` DF2 · <a href="docs/assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg">FP8 128G Max</a> · `147.0` DF2</sub> | <a href="docs/assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg" width="165" alt="DS41 685B on 1x RTX PRO 6000 + sim-256G M5 Ultra"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`97.7` C=1 · `197.3` C=16 tok/s** *(SIM 256G)* | — |
| **[2× RTX PRO 6000 (`192 GiB`)](docs/HARDWARE_MATRIX.md#2x-rtx-pro-6000)** | — | `./hybridafd plan` | <a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="165" alt="DS41 685B on 2x RTX PRO 6000 + 2x M5 Ultra 25G+ TB5 NIC TB5 RDMA"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`150.5` C=1 · `376.0` C=16 tok/s** *(25G+ TB5 NIC + TB5 RDMA, `61.2 GiB`/Mac)* |
| **[2× DGX Spark (`243 GiB`)](docs/HARDWARE_MATRIX.md#2x-dgx-spark)** | <a href="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg" width="165" alt="DS41 685B on 2x DGX Spark + 128G M5 Max"></a><br>**[DeepSeek-V4.1-Flash 685B](docs/models/deepseek-v41-flash.md)** · **`37.1` C=1 · `65.0` C=8 tok/s** (`128G M5 Max`) | `./hybridafd plan` | `./hybridafd plan` |

*Have a different GPU/Mac combination? Solve your exact split offline:* `./hybridafd plan --vram <gpu-gib> --mac-ram <mac-gib> --model auto`

*Looking for additional DeepSeek-V4.1-Flash topologies (Dual 10GbE, TB5 TCP, 2× DGX Spark + 2× Mac, RAM Engram)? See [v0.1.0 Historical Reference →](docs/models/deepseek-v41-flash.md#4b-additional-measured-topologies-v010-historical-reference).*

---

## Supported Models

| Model | Parameters (Total / Active) | Official Checkpoint & Drafter | Context | Verified Profiles | Model Guide |
|---|---|---|---:|---:|---|
| **[DeepSeek-V4.1-Flash](docs/models/deepseek-v41-flash.md)**<br>[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | `685B` / `37B` active (`40L`, `384` experts, `188.8 GiB` Async-NVMe Engram) | `MXFP4` · Adaptive `DSpark-7` | `131K` | `5` hybrid | [**Setup & Profiles →**](docs/models/deepseek-v41-flash.md) |
| **[Qwen4-35B-A3B](docs/models/qwen4-35b.md)**<br>[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [`BF16`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `35B` / `3B` active (`40L` GDN+QSA, `256` experts, unmodified HF weights) | `FP8-B128` & Lossless `BF16` · Official `MTP-1` + opt-in `DFlash2` | `1M` (`2× 1M` / `4× 480K`) | `5` hybrid + `4` `--standalone` | [**Setup & Profiles →**](docs/models/qwen4-35b.md) |

*Every verified profile enforces exact `0-ULP` Metal parity, 0 MB macOS swap growth (`0.00 MB` Δswap), and 3-way roofline/parity-cost verification on NVIDIA Blackwell (`sm_120` RTX + `sm_121` DGX Spark) and Apple Silicon Macs (Metal 4).*

---

## Featured Hardware Profiles

Representative setups across both supported model families — all running **lossless BF16 TCP wire**, **SHA-256 bit-exact speculative decoding**, and **0 MB macOS swap growth (`0.00 MB` Δswap)**. Click any card for the full SVG summary.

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
<img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x M5 Ultra 25G+ TB5 NIC TB5 RDMA DeepSeek-V4.1-Flash"><br>
<strong><code>2× RTX PRO 6000</code> (<code>192 GiB</code>) + <code>2× 512 GB M5 Ultra</code> · DeepSeek-V4.1-Flash <code>685B</code></strong><br>
<em><code>25G+ TB5 NIC</code> (ConnectX-5 via TB5 PCIe, ~21–28.5 Gb/s TCP, MTU 2034) + <code>4× TB5 RDMA EP=2</code> · <code>K=22</code> · <code>61.2 GiB</code>/Mac · Async-NVMe</em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json">25G+ TB5 Receipt</a> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json">10GbE Baseline</a>
<ul>
<li><strong>C=1 Decode:</strong> <strong>150.47 tok/s</strong> (<code>61.76</code> live OFF, <strong>2.44×</strong>, <strong>+5.9%</strong> vs 10GbE, <code>8/8</code> exact) · <strong>C=2 / 4 / 8 / 16 (wall):</strong> 177.4 / 257.8 / 269.6 / <strong>376.0 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> <strong>8,019</strong> (<strong>+11.0%</strong>) / <strong>12,359 tok/s</strong> (<strong>+7.7%</strong> vs 10GbE, <code>0.02s</code> / <code>0.06s</code> warm) · <a href="docs/HIGH_SPEED_FABRIC.md">High-Speed Fabric Guide →</a></li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="400" alt="2x RTX PRO 6000 + 2x M5 Ultra 25G+ TB5 NIC TB5 RDMA DS41 card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/fabric.svg" width="100%" alt="1x RTX PRO 6000 + sim-96 GB M5 Ultra Qwen4 BF16 25G+ TB5 NIC"><br>
<strong><code>1× RTX PRO 6000</code> (<code>96 GiB</code>) + <code>sim-96 GB M5 Ultra</code> (<code>78G</code> cap) · Qwen4-35B-A3B (BF16, <code>4× 480K</code>)</strong><br>
<em><code>25G+ TB5 NIC</code> (ConnectX-5 via TB5 PCIe, ~21–28.5 Gb/s TCP, MTU 2034) · <code>K=20</code> · direct HF · <code>92.6 GiB</code> VRAM / <code>30.2 GiB</code> Mac</em> · <a href="benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json">25G+ TB5 Receipt</a> · <a href="benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_1m.json">10GbE 2× 1M</a>
<ul>
<li><strong>C=1 Decode:</strong> <strong>158.82 tok/s</strong> opt-in Adaptive DFlash2 (<strong>1.12×</strong> vs <a href="benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json">solo 512G M5 Ultra</a> DFlash2; <code>112.35</code> MTP-1 · <code>73.10</code> live OFF · <code>9/9</code> exact)</li>
<li><strong>Batch / Prefill:</strong> <strong>240.2 tok/s</strong> (<code>C=4</code> DFlash2 wall on 4 KV slots) · <strong>200.4 tok/s</strong> (<code>C=8</code> MTP-1 wall) · <strong>5,957</strong> MTP-1 / <strong>6,486 tok/s</strong> DFlash2 32K prefill (<code>0.15s</code> / <code>0.07s</code> warm) with <code>3.8×</code> less Mac RAM</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="400" alt="Qwen4 BF16 1x RTX PRO 6000 + sim-96G M5 Ultra 25G+ TB5 NIC card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/fabric.svg" width="100%" alt="SIM 1x RTX 5090 + 128 GB M5 Max Qwen4 FP8"><br>
<strong>SIM <code>1× RTX 5090</code> (<code>31.8 GiB</code> cap) + <code>128 GB M5 Max</code> · Qwen4-35B-A3B (FP8)</strong><br>
<em><code>2.5GbE</code> · <code>K=21</code> · direct HF · <code>31.6 GiB</code> VRAM / <code>14.5 GiB</code> Mac</em> · <a href="benchmarks/receipts/qwen4_35b_fp8_sim5090_m5max128.json">Receipt</a>
<ul>
<li><strong>C=1 Decode:</strong> <strong>95.74 tok/s</strong> (MTP-1) · <strong>143.83 tok/s</strong> opt-in DFlash2 (<strong>1.16×</strong> vs <a href="benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json">solo 128G M5 Max</a> DFlash2; <code>155.7</code> code, <code>200.4</code> rewrite, <code>10/10</code> exact)</li>
<li><strong>Batch / Memory:</strong> <strong>177.0 tok/s</strong> (<code>C=8</code> DFlash2 wall · <code>168.4</code> <code>C=8</code> MTP-1) · <strong>1,464 tok/s</strong> 32K prefill (<code>0.18s</code> warm) with <code>3.1×</code> less Mac RAM</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg"><img src="docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg" width="400" alt="Qwen4 FP8 SIM 1x RTX 5090 + 128G M5 Max card"></a></td>
</tr>


<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/fabric.svg" width="100%" alt="2x DGX Spark + 128 GB M5 Max DeepSeek-V4.1-Flash"><br>
<strong><code>2× DGX Spark GB10</code> (<code>243 GiB</code>) + <code>128 GB M5 Max</code> · DeepSeek-V4.1-Flash <code>685B</code></strong><br>
<em><code>400G RoCEv2 + 2.5GbE</code> · <code>K=25</code> · <code>101.4 GiB</code> Mac wired (OOM+OOM unlock)</em> · <a href="benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json">Receipt</a>
<ul>
<li><strong>C=1 Decode:</strong> <strong>37.11 tok/s</strong> (<code>15.97</code> OFF, <code>8/8</code> exact) · <strong>C=2 / 4 / 8:</strong> 50.6 / 53.3 / <strong>65.0 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 1,410 / <strong>2,080 tok/s</strong> (<code>0.24s</code> / <code>0.27s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg" width="400" alt="2x DGX Spark + 128 GB M5 Max DS41 card"></a></td>
</tr>
</tbody>
</table>

> **All 14 verified hybrid + standalone profiles** are indexed in [**`docs/HARDWARE_MATRIX.md`**](docs/HARDWARE_MATRIX.md), [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md), and each model guide. For `25G+ TB5 NIC` / `25GbE+` Mac + Linux fabric tuning and verification (`./hybridafd tune --check-fabric`), see [**`docs/HIGH_SPEED_FABRIC.md`**](docs/HIGH_SPEED_FABRIC.md).

### Single-Machine Standalone Mode (`--standalone`)

When a model already fits on a single host, `./hybridafd serve --standalone` runs the exact same CUDA Graphs / Metal 4 NAX + Adaptive `DFlash2` engine locally with zero conversion on unmodified official Hugging Face checkpoints (`0.00 MB` Δswap, `100%` SHA-256 bit-exact):

| Standalone Host (`--standalone`) | Model & Weights | C=1 Decode (`DFlash2` / `MTP-1` / `OFF`) | Peak Batch | 32K Cold Prefill | Warm TTFT | Memory |
|---|---|---:|---:|---:|---:|---|
| **[1× RTX PRO 6000 (`96 GiB`)](benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **350.1** / `252.4` / `180.5` | **390.5** (`C=4 DF2`) | **18,506 tok/s** | `0.043s` | `63.1 GiB` VRAM |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json)** | Qwen4-35B **BF16** | **142.4** / `118.8` / `86.5` | **170.7** (`C=8 DF2`) | **10,243 tok/s** | `0.099s` | `115.2 GiB` Mac |
| **[512 GB M5 Ultra](benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **174.4** / `140.7` / `109.9` | **191.8** (`C=8 DF2`) | **9,242 tok/s** | `0.097s` | `83.1 GiB` Mac |
| **[128 GB M5 Max](benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json)** | Qwen4-35B **FP8** | **123.6** / `99.1` / `74.1` | **122.4** (`C=4 MTP-1`) | **4,340 tok/s** | `0.106s` | `44.7 GiB` Mac |

*Want to see when adding a GPU via HybridAFD beats standalone Mac (faster `DFlash2` decode & batch, `2× 1M` context, `3–4×` less Mac RAM) vs. when standalone Mac wins on cold prefill? See the [Qwen4-35B-A3B Guide](docs/models/qwen4-35b.md).*

*Methodology note: Profiles marked `SIM` enforce hard GPU VRAM (`31.8 GiB`) and/or Mac wired-memory (`78` / `215 GiB`) caps at 0 MB macOS swap growth (`0.00 MB` Δswap). All concurrency figures report end-to-end wall throughput (`total_out_tokens / wall_s`); `v0.2.1` profiles (`25G+ TB5 NIC` heroes and `128 GB M5 Max` FP8 profiles) use balanced `256`-token technical prompts (`agg_method: "wall"`), whereas prior `v0.2.0` receipts and standalone baselines used the original `128`-token mixed prompts (not directly cross-comparable across prompt sets). Exact cap metadata and empirical roofline audits are recorded in every linked JSON receipt.*

---

## Quick Start

HybridAFD uses a zero-SSH per-machine CLI with six subcommands (`plan`, `download`, `worker`, `serve`, `tune`, `monitor`). Each command runs strictly on the local machine where you invoke it.

**Requirements (Prebuilt Binaries):**
- **Mac:** Apple Silicon (`64 GB`–`512 GB`), **macOS `26.0+` (Metal 4)**, **Python `3.9+`**, and **`hf` CLI** (`pip install huggingface-hub`).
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
python3 scripts/fetch_binaries.py --version v0.2.1
```

<details>
<summary>Alternative install options: Manual <code>curl</code> verification, Prebuilt GHCR Docker image, or Native Source Build</summary>

- **Manual `curl` + SHA-256 & SLSA attestation verification (macOS example):**
  ```bash
  curl -fSLO https://github.com/swbiggart/HybridAFD/releases/download/v0.2.1/hybridafd-v0.2.1-darwin-arm64.tar.gz
  curl -fSLO https://github.com/swbiggart/HybridAFD/releases/download/v0.2.1/SHA256SUMS.txt
  shasum -a 256 -c SHA256SUMS.txt --ignore-missing
  gh attestation verify hybridafd-v0.2.1-darwin-arm64.tar.gz -R swbiggart/HybridAFD
  mkdir -p .build/bin && tar -xzf hybridafd-v0.2.1-darwin-arm64.tar.gz -C .build/bin --strip-components=1
  # If downloaded via a web browser, clear macOS quarantine after verification:
  xattr -dr com.apple.quarantine .build/bin
  ```
- **Prebuilt multi-arch GHCR Docker image (`linux/amd64` `sm_120` & `linux/arm64` `sm_121`):**
  ```bash
  docker pull ghcr.io/swbiggart/hybridafd:0.2.1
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
- **Exact Parity Scope:** All TCP transfers carry lossless raw BF16 activations. Every published receipt is verified SHA-256 bit-exact comparing **speculative decoding `ON == OFF`** on the same engine and `K` split (`8/8`–`10/10` prompts), plus identical-prompt **`cold == warm`** prefix-cache exactness. *(Cross-device CUDA↔Metal reduction order and changing `K`/`TP` can differ at ULP level on near-tie greedy tokens vs. a single-machine run.)*
- **Authenticated by Default:** `./hybridafd serve` binds `127.0.0.1:28130` by default and requires `--api-key` / `HYBRIDAFD_API_KEY` for non-loopback binds; `./hybridafd worker` requires a shared `AFD_OP_HELLO` token (`HYBRIDAFD_TOKEN`) on non-loopback binds and supports `--allow-peer <gpu-ip>` (see [`SECURITY.md`](SECURITY.md)).

---

## Documentation & License

- **[Hardware Matrix](docs/HARDWARE_MATRIX.md)** — Full GPU × Mac lookup table and every verified profile grouped by GPU.
- **[DeepSeek-V4.1-Flash Model Guide](docs/models/deepseek-v41-flash.md)** — Architecture, shard prep, certified profiles with SVG cards, copy-paste launch commands, and parity matrix.
- **[Qwen4-35B-A3B Model Guide](docs/models/qwen4-35b.md)** — Official `FP8-B128` & lossless `BF16` direct-HF setup, split profiles + `--standalone` baseline, opt-in `DFlash2`, and parity matrix.
- **[Benchmarks & Receipts](docs/BENCHMARKS.md)** · **[High-Speed Fabric](docs/HIGH_SPEED_FABRIC.md)** · **[Architecture](docs/ARCHITECTURE.md)** · **[Hardware & Networking](docs/HARDWARE_AND_NETWORKING.md)** · **[Versioning](docs/VERSIONING.md)**
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md) · [License (Apache-2.0)](LICENSE) · [Notice](NOTICE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
