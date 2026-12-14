# zai-org/GLM-5.3-Flash (`FP8-B128` + 5L `DFlash2`)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation for **zai-org/GLM-5.3-Flash** (`FP8-B128` E4M3 official checkpoint + KDA hybrid attention + 5-layer `DFlash2` speculative drafter + growing paged KV) directly from the unmodified official Hugging Face checkpoint across **NVIDIA Blackwell GPUs (`sm_120` RTX)** and **Apple Silicon Macs (`512 GB` M5 Ultra, Metal 4)**.

- **Official Checkpoint:** `glm-5.3-flash-fp8` — [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (`340B` total / `15B` active parameters, `45` layers: `3` dense prefix layers + `42` routed MoE layers with `H=4096`, `I=2048`, `288` routed experts, top-8, clamped SwiGLU `limit=10.0`, `6.75 GiB`/MoE layer).
- **Zero-Conversion Direct HF Loading:** Both the Linux CUDA coordinator and the Apple Silicon Metal 4 worker load the official per-expert split `FP8-B128` safetensors directly with `0-ULP` Metal 4 tuned kernels (`tuning/apple_m5_ultra_fp8.json`) and exact FP32 routed+shared combine on CUDA.
- **High-Acceptance `DFlash2` Speculative Decoding:** The 5-layer `DFlash2` drafter (`block=8`, `0.93 GiB` on device) achieves **`75.9–80.3%` acceptance** across code, math, and prose, nearly doubling `C=1` decode throughput (`1.89×–1.93×`) with `7/7` SHA-256 bit-exact output parity against `--no-drafts`.

---

## Certified `v0.4.0` Profiles

All profiles below are certified on the `v0.4.0` engine with `DFlash2` (`block=8`), growing paged KV (`TF_KV_PAGES=on`, `512` tokens/page, `6.38 MiB`/page), Metal 4 `0-ULP` FP8 tuned kernels (`tuning/apple_m5_ultra_fp8.json`), pre-armed spin-wait decode, `0.00 MB` macOS Δswap, `7/7` SHA-256 bit-exact `DFlash2 ON == OFF` parity, and exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & KV | C=1 (`DFlash2` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **sim-1× RTX 5090** (`31.8 GiB` cap) + **512 GB M5 Ultra** (`100GbE`) | `K=3`, Paged KV | **57.71** / 29.83 tok/s (`1.93×`) | `61.4 / 84.5 /` **89.1** | `570` / `612 tok/s` | **3.231s** / **2.370s** | `30.65 GiB` / `284.08 GiB` | [JSON](../../benchmarks/receipts/glm53_flash_fp8_sim5090_m5ultra512.json) |
| **1× RTX PRO 6000** (`96 GiB`) + **512 GB M5 Ultra** (`100GbE`) | `K=12`, Paged KV | **70.32** / 37.27 tok/s (`1.89×`) | `78.3 / 98.6 /` **100.6** | `689` / `750 tok/s` | **2.637s** / **1.827s** | `92.04 GiB` / `223.32 GiB` | [JSON](../../benchmarks/receipts/glm53_flash_fp8_1x6000_m5ultra512.json) |

- **Single `32 GiB` GPU + `512 GB` Mac Studio:** At `K=3` (all 3 dense prefix layers + attention/KDA/shared experts + `DFlash2` local on GPU = `30.65 GiB` peak VRAM, `42` routed MoE layers = `284.08 GiB` wired on Mac), `GLM-5.3-Flash` sustains **`57.71 tok/s` `C=1`** (`60.95` code, `64.72` math) and **`89.12 tok/s` `C=8` aggregate**.
- **Scaling to `1× RTX PRO 6000` (`96 GiB`):** Raising `K=3 → K=12` (`92.04 GiB` peak VRAM, `223.32 GiB` Mac wired) lifts `C=1` to **`70.32 tok/s`** (`73.58` code), `C=8` to **`100.58 tok/s`** (`C=4` `98.60 tok/s`), and `32K` cold prefill to **`750.0 tok/s`** (`1.827s` warm TTFT).
- *Warm TTFT note:* Warm prefix-cache snapshots align on KDA page boundaries (`6,144` cached tokens on the `7,847–7,848`-token `8K` prompt), yielding `1.827–3.231s` warm TTFT with exact `cold == warm` parity.

---

## Quick Start

```bash
# 1. Plan an offline split (zero SSH, read-only)
./hybridafd plan --vram 32 --mac-ram 512 --model glm-5.3-flash-fp8
./hybridafd plan --vram 96 --mac-ram 512 --model glm-5.3-flash-fp8

# 2. Download official checkpoint
./hybridafd download --model glm-5.3-flash-fp8 --role mac --local-layers 3 --dir ~/models/GLM-5.3-Flash-FP8
./hybridafd download --model glm-5.3-flash-fp8 --role gpu --local-layers 3 --dir /srv/models/glm53-flash-fp8

# 3. Start Mac Metal 4 worker (Terminal 1) and Linux CUDA coordinator (Terminal 2)
sudo sysctl iogpu.wired_limit_mb=0
./hybridafd worker --model glm-5.3-flash-fp8 --weights ~/models/GLM-5.3-Flash-FP8 --local-layers 3
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model glm-5.3-flash-fp8 \
  --weights /srv/models/glm53-flash-fp8 --local-layers 3 \
  --drafter /srv/models/glm53-flash-dflash2 --worker <MAC_LAN_IP>:29950
```
