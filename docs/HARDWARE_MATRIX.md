# Hardware Matrix

Pick your GPU and Mac combination below to see verified splits, throughput, and memory residency, or jump directly to a model guide.

[← Back to README](../README.md) · [DeepSeek-V4.1-Flash Guide](models/deepseek-v41-flash.md) · [Qwen4-35B-A3B Guide](models/qwen4-35b.md) · [Benchmarks & Receipts](BENCHMARKS.md)

Have a custom GPU VRAM / Mac RAM combination? Solve the exact optimal split offline in one command:

```bash
./hybridafd plan --vram 32 --mac-ram 48 --model auto
```

---

## 1. Quick Lookup (`GPU × Single / Dual Mac`)

| GPU Host | `1×` Mac (`96–128 GB`) | `1×` Mac Studio (`256–512 GB`) | `2×` Mac Studio (`96+ GB` ea, `EP=2`) |
|---|---|---|---|
| [**1× RTX 5090 (`32 GiB`)**](#1x-rtx-5090) | <a href="assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg"><img src="assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg" width="175" alt="Qwen4-35B-A3B on SIM 5090 + 128G Max"></a><br>[**Qwen4-35B-A3B** (FP8)](#1x-rtx-5090) · `143.8 C=1 DFlash2 · 177.0 C=8 DFlash2 tok/s` *(SIM)*<br>[**Qwen4-35B-A3B** (BF16)](#1x-rtx-5090) · `128.1 C=1 DFlash2 · 165.8 C=4 MTP-1 tok/s` *(SIM)* | <a href="assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="175" alt="DeepSeek-V4.1-Flash on sim-5090 (31.8G) + 512G Ultra (TP=1 K=0)"></a><br>[**DeepSeek-V4.1-Flash** (685B)](#1x-rtx-5090) · `81.7 C=1 · 202.8 C=16 tok/s` *(SIM)* | — |
| [**1× RTX PRO 6000 (`96 GiB`)**](#1x-rtx-pro-6000) | <a href="assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="175" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC)"></a><br>[**Qwen4-35B-A3B** (BF16)](#1x-rtx-pro-6000) · `158.8 C=1 DFlash2 · 240.2 C=4 DFlash2 tok/s` *(SIM)*<br>[**Qwen4-35B-A3B** (FP8)](#1x-rtx-pro-6000) · `147.0 C=1 DFlash2 · 188.3 C=8 DFlash2 tok/s` | <a href="assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg"><img src="assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg" width="175" alt="DeepSeek-V4.1-Flash on 1× RTX 6000 + 256+ GB Ultra (K=10, NVMe)"></a><br>[**DeepSeek-V4.1-Flash** (685B)](#1x-rtx-pro-6000) · `97.7 C=1 · 197.3 C=16 tok/s` *(SIM)* | — |
| [**2× RTX PRO 6000 (`192 GiB`)**](#2x-rtx-pro-6000) | — | — | <a href="assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="175" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× 512G Ultra (25G+ TB5 NIC + TB5 RDMA)"></a><br>[**DeepSeek-V4.1-Flash** (685B)](#2x-rtx-pro-6000) · `150.5 C=1 · 376.0 C=16 tok/s` |
| [**2× DGX Spark (`243 GiB`)**](#2x-dgx-spark) | <a href="assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg"><img src="assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg" width="175" alt="DeepSeek-V4.1-Flash on 2× DGX Spark + 128G M5 Max"></a><br>[**DeepSeek-V4.1-Flash** (685B)](#2x-dgx-spark) · `37.1 C=1 · 65.0 C=8 tok/s` | — | — |

*Single-Mac (`1×`) and Dual-Mac `EP=2` (`2×`) columns are separated so scaling is directly comparable. Click any thumbnail for the full SVG card, or click a model label to jump to its rig table below.*

*Concurrency prompt-set disclosure: every Peak Batch figure reports end-to-end wall throughput (`total_out_tokens / wall_s`). Profiles certified in `v0.2.1` (`25G+ TB5 NIC` heroes and both `128 GB M5 Max` FP8 profiles) use balanced `256`-token technical prompts (`agg_method: "wall"`), whereas prior `v0.2.0` receipts used the original `128`-token mixed prompts — concurrency columns are not directly cross-comparable across those two prompt sets.*

*Looking for additional DeepSeek-V4.1-Flash topologies measured on `v0.1.0` (Dual 10GbE Striped, TB5 Plain TCP, RTX-RAM Engram, or `2× DGX Spark` variants)? See [Section 4b of the DeepSeek-V4.1-Flash guide](models/deepseek-v41-flash.md#4b-additional-measured-topologies-v010-historical-reference).*

---

## 2. Verified Profiles by GPU

<a id="1x-rtx-5090"></a>
### 1× RTX 5090 (`32 GiB`, `sm_120`) + Mac

| Card | Model & Quant | Mac & Interconnect | Split | C=1 Decode | Peak Batch | 32K Cold / Warm | VRAM / Mac Wired | Receipt |
|---|---|---|---|---:|---:|---:|---:|---|
| <a href="assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg"><img src="assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg" width="150" alt="Qwen4-35B-A3B on SIM 5090 + 96G+ Ultra 10G"></a> | [**Qwen4-35B-A3B**](models/qwen4-35b.md)<br><sub>Lossless BF16 · MTP-1</sub> | SIM 5090 + 96G+ Ultra 10G | `K=10` | **103.6 tok/s** | `165.8` (C=4 MTP-1) | `2,906` tok/s / `0.17s` | `31.6` / `45.2 GiB` Mac | [SVG](assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg) · [JSON](../benchmarks/receipts/qwen4_35b_bf16_sim5090_m5ultra_10gbe.json) |
| <a href="assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg"><img src="assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg" width="150" alt="Qwen4-35B-A3B on SIM 5090 + 128G Max"></a> | [**Qwen4-35B-A3B**](models/qwen4-35b.md)<br><sub>FP8-B128 · MTP-1</sub> | SIM 5090 + 128G Max | `K=21` | **95.7 tok/s** | `177.0` (C=8 DFlash2) | `1,452` tok/s / `0.19s` | `31.6` / `14.5 GiB` Mac | [SVG](assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg) · [JSON](../benchmarks/receipts/qwen4_35b_fp8_sim5090_m5max128.json) |
| <a href="assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="150" alt="DeepSeek-V4.1-Flash on sim-5090 (31.8G) + 512G Ultra (TP=1 K=0)"></a> | [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md)<br><sub>MXFP4 · DSpark-7</sub> | sim-5090 (31.8G) + 512G Ultra (TP=1 K=0) | `K=0` | **81.7 tok/s** | `202.8` (C=16) | `1,541` tok/s / `0.09s` | `23.8` / `276.2 GiB` Mac | [SVG](assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg) · [JSON](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) |

Plan a custom split on this tier: `./hybridafd plan --vram 32 --gpus 1 --mac-ram 48 --model auto`

<a id="1x-rtx-pro-6000"></a>
### 1× RTX PRO 6000 (`96 GiB`, `sm_120`) + Mac Studio

| Card | Model & Quant | Mac & Interconnect | Split | C=1 Decode | Peak Batch | 32K Cold / Warm | VRAM / Mac Wired | Receipt |
|---|---|---|---|---:|---:|---:|---:|---|
| <a href="assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg"><img src="assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg" width="150" alt="Qwen4-35B-A3B on RTX 6000 Max-Q + 96G+ Ultra"></a> | [**Qwen4-35B-A3B**](models/qwen4-35b.md)<br><sub>Lossless BF16 · MTP-1</sub> | RTX 6000 Max-Q + 96G+ Ultra *(SIM 96 GB M5 Ultra)* | `K=20` | **118.5 tok/s** | `186.0` (C=2 DFlash2) | `4,040` tok/s / `0.17s` | `93.6` / `30.2 GiB` Mac | [SVG](assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg) · [JSON](../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_1m.json) |
| <a href="assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="150" alt="Qwen4-35B-A3B on RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC)"></a> | [**Qwen4-35B-A3B**](models/qwen4-35b.md)<br><sub>Lossless BF16 · MTP-1</sub> | RTX PRO 6000 + 96G+ Ultra (25G+ TB5 NIC) *(SIM 96 GB M5 Ultra)* | `K=20` | **112.3 tok/s** | `240.2` (C=4 DFlash2) | `5,957` tok/s / `0.15s` | `92.6` / `30.2 GiB` Mac | [SVG](assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg) · [JSON](../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json) |
| <a href="assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg"><img src="assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg" width="150" alt="DeepSeek-V4.1-Flash on 1× RTX 6000 + 256+ GB Ultra (K=10, NVMe)"></a> | [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md)<br><sub>MXFP4 · DSpark-7</sub> | 1× RTX 6000 + 256+ GB Ultra (K=10, NVMe) *(SIM 256 GB M5 Ultra)* | `K=10` | **97.7 tok/s** | `197.3` (C=16) | `2,630` tok/s / `0.08s` | `93.7` / `207.2 GiB` Mac | [SVG](assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg) · [JSON](../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) |
| <a href="assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg"><img src="assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg" width="150" alt="Qwen4-35B-A3B on 1× 6000 + 128G Max"></a> | [**Qwen4-35B-A3B**](models/qwen4-35b.md)<br><sub>FP8-B128 · MTP-1</sub> | 1× 6000 + 128G Max | `K=20` | **94.7 tok/s** | `188.3` (C=8 DFlash2) | `1,407` tok/s / `0.20s` | `93.5` / `15.2 GiB` Mac | [SVG](assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg) · [JSON](../benchmarks/receipts/qwen4_35b_fp8_1x6000_m5max128.json) |

Plan a custom split on this tier: `./hybridafd plan --vram 96 --gpus 1 --mac-ram 256 --model auto`

<a id="2x-rtx-pro-6000"></a>
### 2× RTX PRO 6000 (`192 GiB`, `sm_120`, TP=2) + Mac Studio

| Card | Model & Quant | Mac & Interconnect | Split | C=1 Decode | Peak Batch | 32K Cold / Warm | VRAM / Mac Wired | Receipt |
|---|---|---|---|---:|---:|---:|---:|---|
| <a href="assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="150" alt="DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× 512G Ultra (25G+ TB5 NIC + TB5 RDMA)"></a> | [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md)<br><sub>MXFP4 · DSpark-7</sub> | 2× RTX PRO 6000 + 2× 512G Ultra (25G+ TB5 NIC + TB5 RDMA) | `K=22` | **150.5 tok/s** | `376.0` (C=16) | `12,359` tok/s / `0.06s` | `186.1` / `61.2 GiB`/Mac | [SVG](assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-512g-ultra-25g-tb5-nic-tb5-rdma/card.svg) · [JSON](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json) |
| <a href="assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/card.svg"><img src="assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/card.svg" width="150" alt="DeepSeek-V4.1-Flash on 2× RTX 6000 Max-Q + 2× 512G Ultra (TB5 RDMA v2)"></a> | [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md)<br><sub>MXFP4 · DSpark-7</sub> | 2× RTX 6000 Max-Q + 2× 512G Ultra (TB5 RDMA v2) | `K=22` | **142.1 tok/s** | `284.1` (C=16) | `11,470` tok/s / `0.09s` | `186.1` / `61.1 GiB`/Mac | [SVG](assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/card.svg) · [JSON](../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json) |

Plan a custom split on this tier: `./hybridafd plan --vram 192 --gpus 2 --mac-ram 256 --model auto`

<a id="2x-dgx-spark"></a>
### 2× DGX Spark GB10 (`243 GiB`, `sm_121`, TP=2) + Mac

| Card | Model & Quant | Mac & Interconnect | Split | C=1 Decode | Peak Batch | 32K Cold / Warm | VRAM / Mac Wired | Receipt |
|---|---|---|---|---:|---:|---:|---:|---|
| <a href="assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg"><img src="assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg" width="150" alt="DeepSeek-V4.1-Flash on 2× DGX Spark + 128G M5 Max"></a> | [**DeepSeek-V4.1-Flash**](models/deepseek-v41-flash.md)<br><sub>MXFP4 · DSpark-7</sub> | 2× DGX Spark + 128G M5 Max | `K=25` | **37.1 tok/s** | `65.0` (C=8) | `2,080` tok/s / `0.27s` | `235.8` / `101.4 GiB` Mac | [SVG](assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg) · [JSON](../benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json) |

Plan a custom split on this tier: `./hybridafd plan --vram 243 --gpus 2 --arch sm_121 --mac-ram 128 --model auto`

---

## 3. Supported Models

| Model | Quant & Drafter | Size | Profiles | Best Verified `C=1` | Best Verified Batch | Model Guide |
|---|---|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 (MXFP4 Exact)** (`deepseek-v41-flash`) | `MXFP4` · Adaptive DSpark-7 | `475.0 GiB` | `5` | **`150.5 tok/s`** | **`376.0 tok/s`** (C=16) | [Setup & Commands →](models/deepseek-v41-flash.md) |
| **Qwen4-35B-A3B (Official Alibaba FP8 Block-128)** (`qwen4-35b-fp8`) | `FP8-B128` · MTP-1 | `56.0 GiB` | `2` | **`147.0 tok/s`** (DFlash2) | **`188.3 tok/s`** (C=8 DFlash2) | [Setup & Commands →](models/qwen4-35b.md) |
| **Qwen4-35B-A3B (Official Alibaba Lossless BF16)** (`qwen4-35b-bf16`) | `BF16` · MTP-1 | `105.0 GiB` | `3` | **`158.8 tok/s`** (DFlash2) | **`240.2 tok/s`** (C=4 DFlash2) | [Setup & Commands →](models/qwen4-35b.md) |

*Profiles tagged `SIM` enforce hard VRAM or Mac wired-memory caps with 0 MB macOS swap growth (`0.00 MB` Δswap).*
