# HybridAFD (`v0.1.0`)

[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Follow on X](https://img.shields.io/badge/Follow_on_X-@woolsey-000000?logo=x&logoColor=white)](https://x.com/woolsey)

**Attention-FFN Disaggregation across NVIDIA Blackwell GPUs and Apple Silicon over standard 10GbE TCP.**

HybridAFD keeps attention, KV cache, shared experts, embeddings, and prefix layers `L0..K-1` on a Linux NVIDIA Blackwell GPU (`RTX PRO 6000`, `RTX 5090`, or `DGX Spark GB10`), while offloading remote routed Mixture-of-Experts layers `L_K..L39` to an Apple Silicon Mac's high-capacity unified memory (`96 GB`–`512 GB Mac Studio` / `128 GB M5 Max`) running custom Metal 4 / NAX kernels over a standard TCP link.


<p align="center">
  <a href="#hybridafd-monitor"><img src="docs/assets/monitor-hero.svg" width="100%" alt="HybridAFD monitor — 2× RTX PRO 6000 + 2× 512 GB M5 Ultra EP=2 Dual 10GbE Overlap Waterfall TUI (262.5 tok/s, 8/8 exact parity)"></a><br>
  <em><a href="#hybridafd-monitor">HybridAFD Overlap Waterfall terminal monitor (<code>./hybridafd monitor --replay</code>)</a></em>
</p>

---

## Supported Models (`v0.1.0`)

| Model | Parameters (Total / Active) | Quant & Drafter | Context | Hardware Profiles | Model Guide |
|---|---|---|---:|---:|---|
| **[DeepSeek-V4.1-Flash](docs/models/deepseek-v41-flash.md)**<br>[`deepseek-ai/DeepSeek-V4.1-Flash-1017` (HF)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | `685B` / `37B` active (`40L`, `384` routed experts, top-6, `188.8 GiB` L1/L14 Engram) | `MXFP4` · Adaptive DSpark-7 | `131K` | `13` Roofline-verified receipts | [**Setup, Profiles & Parity Matrix →**](docs/models/deepseek-v41-flash.md) |

*Additional model families are planned for later releases.*

---

## Hardware-Profile Benchmarks (`DeepSeek-V4.1-Flash`, Async-NVMe Engram)

Find your hardware tier below. All README benchmark rows use **Async-NVMe Engram** (`~1.0–1.7 GiB` GPU-host RAM at `C=1`, `2.1–4.8 GiB` peak on RTX workstations; `~6.8 GiB` on DGX Spark — no `256 GB` workstation RAM required), **lossless BF16 wire** over TCP, `0.00 MB` Mac swap, **true-cold nonce'd prefill** (`0` cached tokens on cold passes), and **Roofline-verified** JSON receipts (empirical DRAM/wire/DVFS roofline + concurrency scaling + warm-prefix cache bounds validated by [`bench/validate_receipts.py`](bench/validate_receipts.py)). Click any card thumbnail to open the full SVG summary card.

### Dual-GPU Workstation (`2× RTX PRO 6000` + `96+ / 256+ GB M5 Ultra`)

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
<img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 RDMA Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 96+ GB M5 Ultra</strong><br>
<em>10GbE + 4× TB5 RDMA auto-GID EP=2 · <code>67.9 GiB</code>/Mac (<code>78 GiB</code> cap)</em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.7</code> C=1 / <code>4.8 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>133.6 tok/s</strong></li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 161.7 / 184.4 / 201.7 / <strong>250.4 tok/s</strong></li>
<li><strong>8K / 32K / 126K Prefill:</strong> 5,651 / 10,459 / <strong>12,025 tok/s</strong> (<code>0.13s</code> warm · <code>0.43s</code> @ 126K)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 RDMA Async-NVMe card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra Dual 10GbE Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 96+ GB M5 Ultra</strong><br>
<em>Dual 10GbE Striped, zero TB5, EP=2 · <code>67.9 GiB</code>/Mac (<code>78 GiB</code> cap)</em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.7</code> C=1 / <code>3.2 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>130.8 tok/s</strong></li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 171.9 / 193.8 / 205.8 / <strong>266.6 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 4,909 / <strong>9,658 tok/s</strong> (<code>0.13s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra Dual 10GbE Async-NVMe card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 256+ GB M5 Ultra Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>1× 256+ GB M5 Ultra</strong><br>
<em>10GbE · <code>138.2 GiB</code> Mac (<code>215 GiB</code> cap)</em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_nvme_engram.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.7</code> C=1 / <code>3.1 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>124.8 tok/s</strong></li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 160.2 / 181.4 / 181.4 / <strong>233.4 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 5,702 / <strong>10,115 tok/s</strong> (<code>0.13s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 256+ GB M5 Ultra Async-NVMe card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 Plain TCP Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 96+ GB M5 Ultra</strong><br>
<em>10GbE + TB5 Plain TCP (<code>--ep-transport tcp</code>, zero <code>rdma_ctl</code>) · <code>67.9 GiB</code>/Mac (<code>78 GiB</code> cap)</em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.7</code> C=1 / <code>3.1 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>124.3 tok/s</strong></li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 167.2 / 197.6 / 204.7 / <strong>260.1 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 5,730 / <strong>10,267 tok/s</strong> (<code>0.12s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 Plain TCP Async-NVMe card"></a></td>
</tr>
</tbody>
</table>

*High-RAM workstation receipts using `RTX RAM` Engram (`185.1–185.4 GiB` host RSS) — **`134.4 tok/s`** (`2× Mac 4× TB5 RDMA`, `257.0` @ C=16), **`130.6 tok/s`** (`2× Mac Dual 10GbE Striped`, `262.5` @ C=16), and **`126.3 tok/s`** (`1× Mac`, `234.1` @ C=16) — are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/models/deepseek-v41-flash.md`](docs/models/deepseek-v41-flash.md). Dual 40 Gbps USB4 benchmarks will be added once the new workstation is online.*

### Single-GPU + Mac Studio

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
<img src="docs/assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/fabric.svg" width="100%" alt="1x RTX PRO 6000 + 256+ GB M5 Ultra cluster fabric"><br>
<strong>1× RTX PRO 6000</strong> (<code>96 GiB</code>, TP=1) + <strong>1× 256+ GB M5 Ultra</strong><br>
<em>10GbE · <code>207.2 GiB</code> Mac wired (<code>L10..39</code> sliced, <code>215 GiB</code> cap)</em> · <a href="benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=10</code> (10/30) · <strong>Engram:</strong> Async-NVMe (<code>1.0</code> C=1 / <code>2.1 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>94.9 tok/s</strong></li>
<li><strong>C=2 / 4 / 8:</strong> 126.6 / 147.3 / <strong>144.6 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 2,157 / <strong>2,588 tok/s</strong> (<code>0.14s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg" width="400" alt="1x RTX PRO 6000 + 256+ GB M5 Ultra card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/fabric.svg" width="100%" alt="SIM 1x RTX 5090 + 512 GB M5 Ultra cluster fabric"><br>
<strong>SIM 1× RTX 5090</strong> (<code>31.8 GiB</code> CAP, <code>22.14 GiB</code> peak, TP=1) + <strong>1× 512 GB M5 Ultra</strong><br>
<em>10GbE · <code>276.2 GiB</code> Mac wired</em> · <a href="benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=0</code> (0/40) · <strong>Engram:</strong> Async-NVMe (<code>1.0</code> C=1 / <code>2.1 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>79.5 tok/s</strong></li>
<li><strong>C=2 / 4 / 8:</strong> 109.9 / 132.8 / <strong>142.1 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 1,376 / <strong>1,544 tok/s</strong> (<code>0.15s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="400" alt="SIM 1x RTX 5090 + 512 GB M5 Ultra card"></a></td>
</tr>
</tbody>
</table>

### Dual DGX Spark + Mac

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
<img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/fabric.svg" width="100%" alt="2x DGX Spark + 128 GB M5 Max cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> (<code>243.4 GiB</code> usable, 400G RoCEv2) + <strong>128 GB M5 Max MacBook Pro</strong><br>
<em>2.5GbE · native hardware, OOM+OOM unlock · <code>101.4 GiB</code> Mac</em> · <a href="benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=25</code> (25/15) · <strong>Engram:</strong> Async-NVMe (<code>6.77 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>37.5 tok/s</strong></li>
<li><strong>C=2 / 4 / 8:</strong> 40.7 / 54.6 / <strong>61.7 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 1,456 / <strong>2,396 tok/s</strong> (<code>0.23s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg" width="400" alt="2x DGX Spark + 128 GB M5 Max card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/fabric.svg" width="100%" alt="2x DGX Spark + 256+ GB M5 Ultra cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> + <strong>1× 256+ GB M5 Ultra</strong><br>
<em>2.5GbE · <code>138.2 GiB</code> Mac</em> · <a href="benchmarks/receipts/workstation_2spark_256g_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>6.76 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>40.2 tok/s</strong></li>
<li><strong>C=2 / 4 / 8:</strong> 52.2 / 59.0 / <strong>68.8 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 536 / <strong>2,335 tok/s</strong> (<code>0.21s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/card.svg" width="400" alt="2x DGX Spark + 256+ GB M5 Ultra card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/fabric.svg" width="100%" alt="2x DGX Spark + 2x 96+ GB Mac cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> + <strong>2× 96+ GB Mac</strong><br>
<em>2.5GbE + 4× TB5 RDMA EP=2 · <code>67.9 GiB</code>/Mac</em> · <a href="benchmarks/receipts/workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>6.78 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>41.1 tok/s</strong></li>
<li><strong>C=2 / 4 / 8:</strong> 53.8 / 61.0 / <strong>69.7 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 1,489 / <strong>2,410 tok/s</strong> (<code>0.24s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/card.svg"><img src="docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/card.svg" width="400" alt="2x DGX Spark + 2x 96+ GB Mac card"></a></td>
</tr>
</tbody>
</table>

*Methodology note: Every profile labeled `96+ GB` or `256+ GB` ran with a hard worker-enforced wired memory cap (`78.0 GiB` or `215.0 GiB`, `0.00 MB` swap, `0` overflows; `67.9 GiB`/Mac on `2× 96+ GB`, `138.2 GiB` on `1× 256+ GB` `K=20`, and `207.2 GiB` active `L10..39` slice on `1× RTX PRO 6000` `K=10`) on `512 GB M5 Ultra` hardware sharing the identical `1,228 GB/s` unified memory bus. `SIM 1× RTX 5090` is an explicitly capped `31.8 GiB` VRAM measurement on Blackwell GB202 hardware (`22.14 GiB` peak VRAM). `128 GB M5 Max` is native hardware. Exact cap metadata is recorded in each linked JSON receipt.*

---

## Prerequisites

### Prebuilt Binaries (Recommended — Zero Dev Tools Required)

- **Apple Silicon Mac:** `96 GB`–`512 GB`, **macOS `26.0+` (Metal 4)**, **Python `3.9+`**, and **`hf` CLI** (`pip install huggingface-hub`). No Xcode or Zig required when installing prebuilt release binaries via [`scripts/fetch_binaries.py`](scripts/fetch_binaries.py).
- **Linux NVIDIA Blackwell GPU Host** (`x86_64` RTX `sm_120` or `aarch64` DGX Spark `sm_121`): **Ubuntu `24.04+` (`glibc >= 2.38`)**, **NVIDIA Blackwell driver**, **CUDA `13.3` runtime**, and **`libnccl2`** (or Docker + NVIDIA Container Toolkit), plus **Python `3.9+`** and **`hf` CLI**.

### Building From Source (Optional)

Clone with the single pinned upstream `third_party/tensorfold` (`v1.3.8`, `fb00ac31e`) submodule (required for `docker compose build` from source; native build scripts also auto-initialize it, and prebuilt binary / GHCR users only need a plain `git clone`):

```bash
git clone --recurse-submodules https://github.com/swbiggart/HybridAFD.git
cd HybridAFD
```

- **Mac:** Apple Silicon Mac (`macOS 26.0+`), Full Xcode + Metal Toolchain (`xcrun metal`, `clang++`), and **Zig `0.17.0`**.
- **Linux:** **CUDA `13.3`** (or CUDA `13.0+` on DGX Spark `aarch64`; **`libnccl2` is optional for source builds** via `-DHYBRIDAFD_NO_NCCL`, auto-detected by [`scripts/build_cuda.sh`](scripts/build_cuda.sh)) + **Zig `0.17.0`**, or Docker + NVIDIA Container Toolkit ([`docker/Dockerfile`](docker/Dockerfile)).
- *Windows 11 users:* Native Win32 is not supported; see the experimental/untested [Windows 11 via WSL2 guide](docs/HARDWARE_AND_NETWORKING.md#4-windows-11-via-wsl2-experimental--untested).

### Network

- **GPU ↔ Mac Link:** Standard TCP/IP (direct 10GbE recommended; 2.5GbE supported with soft RTT warning).
- **2-Mac `EP=2` Fabrics:** HybridAFD supports **4× Thunderbolt 5 RDMA** (in-bridge or out-of-bridge RoCEv2 GID), **plain TCP over TB5** (`--ep-transport tcp`, zero Recovery mode), **Dual 10GbE Striped**, and **Dual 40 Gbps USB4** (see [`docs/HARDWARE_AND_NETWORKING.md`](docs/HARDWARE_AND_NETWORKING.md)).

---

## Quick Start (Zero-SSH Per-Machine CLI)

HybridAFD uses a zero-SSH per-machine CLI with six explicit subcommands (`plan`, `download`, `worker`, `serve`, `tune`, `monitor`). Every command runs strictly on the local machine where you invoke it.

### 1. Plan Your Split Offline (Either Machine)

```bash
# List all receipt-backed hardware presets
./hybridafd plan --list-presets

# Inspect a specific preset (e.g., 2x RTX PRO 6000 + 256+ GB Mac Studio with Async-NVMe Engram)
./hybridafd plan --preset 2x-rtx6000-nvme-engram-dsv41

# Or compute an exact offline split for custom hardware (e.g., 1x RTX PRO 6000 + 256 GB Mac Studio)
./hybridafd plan --vram 96 --gpus 1 --mac-ram 256 --model deepseek-v41-flash --engram-offload nvme
```

### 2. Install Prebuilt Binaries, Pull GHCR Image, or Build From Source

- **Option A — Checksum-verified prebuilt release binaries (zero compiler toolchains):**
  ```bash
  git clone https://github.com/swbiggart/HybridAFD.git
  cd HybridAFD
  # On Mac (darwin-arm64) or Linux GPU host (linux-x86_64-sm120 / linux-aarch64-sm121):
  python3 scripts/fetch_binaries.py --version v0.1.0
  ```
  Or fetch, verify, and extract the macOS release tarball manually via `curl` (never sets a Gatekeeper quarantine flag):
  ```bash
  curl -fSLO https://github.com/swbiggart/HybridAFD/releases/download/v0.1.0/hybridafd-v0.1.0-darwin-arm64.tar.gz
  curl -fSLO https://github.com/swbiggart/HybridAFD/releases/download/v0.1.0/SHA256SUMS.txt
  shasum -a 256 -c SHA256SUMS.txt --ignore-missing
  gh attestation verify hybridafd-v0.1.0-darwin-arm64.tar.gz -R swbiggart/HybridAFD
  mkdir -p .build && tar -xzf hybridafd-v0.1.0-darwin-arm64.tar.gz -C .build
  ```
  *Note for browser downloads on macOS:* Unsigned prebuilt binaries downloaded through a web browser carry `com.apple.quarantine`. After verifying the SHA-256 checksum or attestation above, clear quarantine on the extracted directory with:
  ```bash
  xattr -dr com.apple.quarantine .build/bin
  ```
- **Option B — Prebuilt multi-arch GHCR Docker image (`linux/amd64` `sm_120` & `linux/arm64` `sm_121`):**
  ```bash
  # Pull the multi-arch NVIDIA Blackwell CUDA coordinator image from GitHub Container Registry:
  docker pull ghcr.io/swbiggart/hybridafd:0.1.0

  # Launch the coordinator via docker compose (requires Docker + NVIDIA Container Toolkit;
  # defaults to 2 GPUs / TP=2; set CUDA_VISIBLE_DEVICES=0 AFD_TP_SIZE=1 for a single GPU):
  GPU_MODEL_DIR=/srv/models/deepseek-v41-flash-gpu-prepared \
  AFD_PEER_HOST=<MAC_LAN_IP> \
  AFD_LOCAL_LAYERS=20 \
  HYBRIDAFD_TOKEN=<WORKER_TOKEN> \
  docker compose -f docker/docker-compose.yml up
  ```
  *(On 2× DGX Spark, run the same image on Spark Rank 1 with `docker compose -f docker/docker-compose.yml run --rm hybridafd-coordinator rank1` setting `GPU_MODEL_DIR`, `AFD_LOCAL_LAYERS`, `AFD_TP_MASTER=<SPARK0_IP>`, and `HYBRIDAFD_TOKEN=<WORKER_TOKEN>` — `AFD_CKPT_DIR` defaults to `/models/checkpoint`; see [`docs/models/deepseek-v41-flash.md`](docs/models/deepseek-v41-flash.md#55-2-dgx-spark-gb10--mac-128-gb-m5-max-256-gb-2-96-gb-2-256-gb).)*
- **Option C — Build natively from source** (after `git clone --recurse-submodules`):
  ```bash
  # On Apple Silicon Mac:
  bash scripts/build_mac.sh

  # On Linux GPU Host (x86_64 sm_120a or aarch64 DGX Spark sm_121a):
  bash scripts/build_cuda.sh
  # Or build the multi-arch container locally:
  TENSORFOLD_SHA="$(git -C third_party/tensorfold rev-parse HEAD)" docker compose -f docker/docker-compose.yml build
  ```

### 3. Download & Prepare Role-Specific Shards

```bash
# On the Apple Silicon Mac (routed MoE shards L_K..L39 only):
./hybridafd download --model deepseek-v41-flash --role mac --local-layers 20 --dir ~/models/deepseek-v41-flash-mac

# On the Linux GPU host (pull shards & prepare GPU layout + L1/L14 Engram binary tables):
./hybridafd download --model deepseek-v41-flash --role gpu --local-layers 20 --dir /srv/models/deepseek-v41-flash-gpu
python3 slicer/prepare_dsv41_gpu.py --src /srv/models/deepseek-v41-flash-gpu \
  --dst /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --pack-engram
```

Already have local weights? Validate them offline with no network calls:
```bash
./hybridafd download --model deepseek-v41-flash --role mac --weights ~/models/deepseek-v41-flash-mac
```

### 4. Start the Mac Worker & Linux Coordinator

**Terminal 1 — Apple Silicon Mac:**
```bash
# One-time macOS wired memory unlock per reboot (keeps 0.00 MB swap)
sudo sysctl iogpu.wired_limit_mb=0

# Start TCP-only Metal 4 worker (auto-detects LAN IP, generates session token, prints GPU command;
# pass --bind <10gbe-ip> if your Mac has both Wi-Fi/LAN and a dedicated direct 10GbE cable)
./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac --local-layers 20 --gpus 2
```

**Terminal 2 — Linux GPU Host** (paste the one-liner printed by the Mac worker; `--engram-offload auto` maps tables in `rtx_ram` on `>= 220 GiB` hosts or streams via 24-thread async `nvme` at `~1.0–1.7 GiB` host RSS at `C=1` / `2.1–4.8 GiB` peak on RTX hosts, or `~6.8 GiB` on DGX Spark):
```bash
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --engram-offload auto --worker <MAC_LAN_IP>:29950
```

For **2-Mac Expert Parallelism (`EP=2`)** — over **4× Thunderbolt 5 RDMA** (in-bridge or out-of-bridge RoCEv2 GID), **plain TCP over TB5** (`--ep-transport tcp`, zero Recovery mode), **Dual 10GbE Striped**, or **Dual 40 Gbps USB4** — see copy-paste commands in [`docs/models/deepseek-v41-flash.md`](docs/models/deepseek-v41-flash.md) or pass `--mac-count 2` (and optionally `--link-topology dual_10gbe_striped`) to `./hybridafd plan`.

*Optional power-user tip:* The `./hybridafd` CLI never invokes SSH or touches `~/.ssh/config`. If you prefer launching the GPU coordinator over your own SSH session, wrap the printed command yourself: `ssh <gpu-host> 'HYBRIDAFD_TOKEN=... ./hybridafd serve --model ...'`.

### 5. Reproduce Benchmarks, Run Autotuning & Launch `./hybridafd monitor`

```bash
# 1-command benchmark reproduction (C=1, C=2/4/8, cold/warm 8K/32K prefill using bench/prompts.json)
python3 bench/run_bench.py --url http://127.0.0.1:28130 --no-thinking

# Run per-chip Metal 4 Autotuning on Mac (<= 512 MiB synthetic GPU footprint)
./hybridafd tune --quant mxfp4

# Launch the SSH-native Overlap Waterfall TUI (auto-connects to :28130 API + :28131 /afd_stats)
./hybridafd monitor --model deepseek-v41-flash

# Zero-hardware demo: replay any committed benchmark receipt locally
./hybridafd monitor --replay benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json --once
```

---

## HybridAFD Monitor

HybridAFD ships a zero-dependency, pure-Python stdlib SSH-native terminal monitor (`./hybridafd monitor`, zero listening ports, zero HTTP server) built around the **Overlap Waterfall** step figure:

- **Placement (one column per layer):** Green CUDA ranks above the wire, violet Metal ranks below it. Thick plies are full layers (`L0..K-1`), the thin spine is attention-only (`L_K+`), and the Metal plies start exactly where the full CUDA layers stop. Rank shades (`GPU0`/`GPU1`, `Mac0`/`Mac1`), per-node GDDR7 / Metal residency, the `LM` head, and the Adaptive DSpark-7 draft slots (filled to the mean accepted depth) sit on the same rows. The wire rule carries the measured link (`10GbE` / `2.5GbE`), `Gb/s`, per-RPC `RTT`, the `EP` shard transport the topology actually reported, and the `bf16 · 0 fp8` guard.
- **Step Overlap Ledger (`serial` vs `actual`):** Non-double-counted decode step drawn to scale: `L0..K-1` CUDA, upper attention, exposed wait, and `LM+DSpark`, with the Metal MoE + wire time slid underneath by the exact `us_overlap_saved` (`1.31×` overlap speedup, `42%` of Metal wall hidden on the 2-Mac Dual 10GbE rig). When idle or mid-prefill the last decode step stays on screen, dimmed.
- **Live `tok/s`, Guards & Honest Fallbacks:** 3-row block `tok/s` from `:28130/health` (with Prometheus `/metrics` delta fallback), a one-row history trace, queue depth in the header, and quiet guards (`local Mac swap` on a rig Mac, dim `this Mac swap` on a remote operator Mac, `unmonitored` off-Mac, `--local-swap-guard auto|on|off`; `reserve`; `host RSS`) that turn red only on a rig breach. Unmonitored ranks render as a dotted outline, live links without explicit speed stay neutral (`link` / `Dual striped`), and coordinators without step timers get a single per-RPC `Metal GPU + worker + wire` line instead of a fabricated figure.
- **Live Worker Sockets & Offline Replay:** Pass repeatable `--worker [id=]host:port` (authenticated via `HYBRIDAFD_TOKEN`) for live per-Mac Metal health sockets, `--once` / `--json` for scripting, or `--replay <receipt.json>` for an interactive zero-hardware replay stepping through the receipt's real measured phases. Renders `92+` columns in full and `72–91` tight, from `22` rows down to `16` (with a clipped resize notice below `72×16`), in TrueColor / 256-color / 16-color, `--theme auto|dark|light` (live OSC 11 probe with adaptive default-foreground `SGR 39` fallback when unconfirmed in `tmux`/`screen`/SSH), and `NO_COLOR` (Metal switches to stripes so it never merges with CUDA). `--ply-mode auto|solid|rows` auto-selects `rows` on macOS Terminal.app and `solid` on modern terminals (`--separate-rows` alias). Keys: `q` quit · `p` pause · `w` (`1s`/`3s`/`10s`, live) · `n`/`Space` (next phase, replay) · `r` (`rows`/`solid`) · `t` (theme) · `?` help.

---

## Precision ("Exact"), Arithmetic Caveats, Offline Operation & Security Defaults

### Zero Outbound Telemetry & Offline Operation

HybridAFD sends **zero** analytics, crash reports, update pings, or outbound telemetry from the CLI, Metal worker, CUDA coordinator, or terminal monitor. After fetching weights (`./hybridafd download`) or release tarballs (`scripts/fetch_binaries.py`), every command (`plan`, `worker`, `serve`, `tune`, `monitor`) runs 100% offline on your private LAN.

### Arithmetic & Numerics Caveats

- **CUDA ↔ Metal non-associativity:** Disaggregating MoE layers across NVIDIA Blackwell CUDA and Apple Silicon Metal is **not** bit-identical to an all-CUDA or all-Metal single-machine run; different FMA / reduction orders and dequantization accumulation can produce ULP-level differences that occasionally shift greedy argmax on near-tie logits.
- **`K`-split & `TP`-size sensitivity:** Moving `--local-layers` (`K`) or changing `TP=1` vs `TP=2` shifts reduction order, so different splits can differ on near-tie greedy tokens.
- **Exact scope of "bit-exact" (`13/13` receipts):** All TCP transfers use **lossless raw BF16**. All `13/13` `v0.1.0` receipts are verified SHA-256 bit-exact comparing **Adaptive DSpark-7 == undrafted** on the **same HybridAFD engine and `K` split** (`8/8`: `7/7` `C=1` prompts + `512`-token copy-rewrite on all `13/13` profiles), plus `8K` identical-prompt **`cold == warm`** prefix cache exact parity on all `13/13` receipts and `126K` cold/warm prefill & cache-hit verification on `2mac_tb5_rdma_nvme`. See the per-receipt parity matrix in [`docs/models/deepseek-v41-flash.md`](docs/models/deepseek-v41-flash.md#6-receipt-exact-parity-matrix).

### Authenticated by Default

- `./hybridafd serve` binds `127.0.0.1:28130` by default and refuses non-loopback binds without `--api-key` / `HYBRIDAFD_API_KEY` (unless `--unsafe-no-auth` / `HYBRIDAFD_ALLOW_UNAUTHENTICATED_LAN=1` is explicitly passed). `/afd_stats`, `/afd_reset_stats`, and `/afd_config` on `:28131` (auto-derived as `api_port + 1`) are protected by API key / loopback checks.
- `./hybridafd worker` requires a shared-secret `AFD_OP_HELLO` token (`HYBRIDAFD_TOKEN` / `--token`) on any non-loopback bind, passes tokens to child processes via environment variables (not `ps`-visible argv), and supports `--allow-peer <gpu-ip>` (see [`SECURITY.md`](SECURITY.md)).

### Engram Host RAM & Async-NVMe Offload

DeepSeek-V4.1-Flash includes `188.8 GiB` of Engram tables (`L1` + `L14`). With `--engram-offload auto`, hosts with `>= 220 GiB` RAM map both tables in RAM (`rtx_ram`), while smaller GPU hosts stream both tables via 24-thread async NVMe `pread` (`--engram-offload nvme`), using **`~1.0–1.7 GiB` host RAM at `C=1`** (`2.1–4.8 GiB` peak, `<= 8 GiB` budget) on RTX workstations and **`~6.8 GiB`** on DGX Spark at **`~0.6%–1.2%` `C=1` decode overhead** (`124.8` vs `126.3 tok/s` on 1-Mac; `133.6` vs `134.4 tok/s` on 2-Mac TB5 RDMA).

---

## Documentation & License

- [DeepSeek-V4.1-Flash Model Guide](docs/models/deepseek-v41-flash.md) — Architecture breakdown, shard prep, all 13 hardware profiles with clickable SVG cards, copy-paste commands, and receipt-exact parity matrix.
- [Benchmarks & Receipts](docs/BENCHMARKS.md) — All 13 Roofline-verified receipts (including `RTX RAM` `134.4` / `130.6` / `126.3 tok/s` runs) and reproduction guide.
- [Architecture](docs/ARCHITECTURE.md) — Single-source-of-truth build, AFD wire protocol (`proto/afd_protocol.h`), `EP=2` topologies, Async-NVMe Engram, and coordinator/worker split.
- [Hardware & Networking Guide](docs/HARDWARE_AND_NETWORKING.md) — Direct 10GbE / Dual 10GbE / 4× TB5 RDMA (in-bridge & out-of-bridge RoCEv2 GID) / TB5 TCP / Dual 40 Gbps USB4 setup, macOS wired memory guard, Blackwell GPU requirements, and experimental WSL2 guidance.
- [Versioning & Compatibility](docs/VERSIONING.md) — SemVer stability promise, `"schema": "hybridafd.<domain>.v1"` lifecycle, `AFD_PROTO_VERSION = 1` wire handshake, and `HYBRIDAFD_*` CLI contracts.
- [Contributing](CONTRIBUTING.md) | [Security Policy](SECURITY.md) | [Changelog](CHANGELOG.md) | [License (Apache-2.0)](LICENSE) | [Notice](NOTICE) | [Third-Party Notices](THIRD_PARTY_NOTICES.md)
