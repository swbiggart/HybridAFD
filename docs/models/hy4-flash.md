# Tencent/Hy4-flash (`FP8-B128` + PCIe NVMe Engram + Built-in 5L `DFly2`)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation for **Tencent/Hy4-flash** (`267.4B` total / `14.0B` active parameters, `42` layers, `FP8-B128` E4M3 routed LatentMoE + `61.5 GiB` FP8-packed / `118.0 GiB` BF16-equiv Engram embedding tables + built-in 5-layer `DFly2` speculative drafter + growing paged KV) directly from the unmodified official Hugging Face checkpoint across **NVIDIA Blackwell GPUs (`sm_120` RTX)** and **Apple Silicon Macs (`128 GB`–`512 GB`, Metal 4)**.

- **Official Checkpoint:** `hy4-flash-fp8` — [`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8) (`267.4B` total / `14.0B` active parameters, `42` layers, `1` dense + `41` routed LatentMoE layers with `H_lat=1536`, `512` routed experts, top-16, clamped SwiGLU `limit=10.0`, `3.38 GiB`/MoE layer, `4` Engram tables at layers `1, 11, 21, 31`).
- **PCIe NVMe Engram Offload (`<= 1 GiB` Host RSS):** Async PCIe Gen4 NVMe Engram streaming (`--engram-offload nvme`) keeps coordinator host RAM below `1 GiB` (`0.78–0.91 GiB` RSS measured) while delivering `7/7` SHA-256 bit-exact parity against `rtx_ram` resident Engram. Always back `--engram-offload nvme` with genuine PCIe NVMe storage (not SATA/HDD).
- **Zero-Conversion Direct HF Loading:** Both the Linux CUDA coordinator and the Apple Silicon Metal 4 worker load the official `tencent/Hy4-flash-FP8` safetensors shards directly with zero repack conversion.

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with built-in 5-layer `DFly2` speculative decoding, growing paged KV (`256` tokens/page), Metal 4 `0-ULP` FP8 tuned kernels (`tuning/apple_m5_{ultra,max}_fp8.json`), pre-armed spin-wait decode (`77.8–120.9 µs` hop overhead), `0.00 MB` macOS Δswap, `7/7` SHA-256 bit-exact `DFly2 ON == OFF` parity, `nvme == rtx_ram` Engram parity, and exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & KV | C=1 (`DFly2` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac / RSS | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **sim-1× RTX 5090** (`31.8 GiB` cap) + **sim-256 GB M5 Ultra** (`215G` cap, `100GbE`) | `K=4`, Paged KV | **46.99** / 35.02 tok/s (`1.34×`) | `53.7 / 81.9 /` **110.8** | `609` / `935 tok/s` | **0.430s** / **0.636s** | `31.74 GiB` / `128.68 GiB` / `0.78 GiB` | [JSON](../../benchmarks/receipts/hy4_flash_fp8_sim5090_m5ultra256.json) |
| **1× RTX PRO 6000** (`96 GiB`) + **128 GB M5 Max** (`2.5GbE` LAN) | `K=22`, Paged KV | **52.90** / 36.99 tok/s (`1.43×`) | `62.5 / 86.1 /` **111.1** | `510` / `738 tok/s` | **0.528s** / **0.836s** | `91.13 GiB` / `67.92 GiB` / `0.91 GiB` | [JSON](../../benchmarks/receipts/hy4_flash_fp8_1x6000_m5max128.json) |

- **Unlocking `128 GB` M5 Max + `2.5GbE` LAN:** Keeping `22` layers local on `1× RTX PRO 6000` (`91.13 GiB` peak VRAM) leaves only `20` routed FP8 LatentMoE layers (`67.92 GiB` wired) on a `128 GB` M5 Max, reaching `52.90 tok/s` `C=1` (`55.95` code) and **`111.13 tok/s` `C=8` aggregate** (`100.0%` live Metal DRAM efficiency) over standard `2.5GbE` wired LAN.
- **Resident Host-RAM Engram (`--engram-offload rtx_ram`):** On Linux hosts with sufficient RAM (`>= 128 GiB` free), `--engram-offload rtx_ram` pins the `61.5 GiB` FP8 Engram tables in host RAM with verified `7/7` SHA-256 bit-exact parity against `--engram-offload nvme`.

---

## Quick Start

```bash
# 1. Plan an offline split (zero SSH, read-only)
./hybridafd plan --vram 32 --mac-ram 256 --model hy4-flash-fp8 --engram-offload nvme
./hybridafd plan --vram 96 --mac-ram 128 --model hy4-flash-fp8 --engram-offload nvme

# 2. Download official checkpoint (ensure Linux model directory sits on PCIe NVMe for --engram-offload nvme)
./hybridafd download --model hy4-flash-fp8 --role mac --local-layers 4 --dir ~/models/Hy4-flash-FP8
./hybridafd download --model hy4-flash-fp8 --role gpu --local-layers 4 --dir /srv/models/hy4-flash-fp8

# 3. Start Mac Metal 4 worker (Terminal 1) and Linux CUDA coordinator (Terminal 2)
sudo sysctl iogpu.wired_limit_mb=0
./hybridafd worker --model hy4-flash-fp8 --weights ~/models/Hy4-flash-FP8 --local-layers 4
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model hy4-flash-fp8 \
  --weights /srv/models/hy4-flash-fp8 --local-layers 4 --engram-offload nvme \
  --worker <MAC_LAN_IP>:29950
```
