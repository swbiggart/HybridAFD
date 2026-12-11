# zai-org/GLM-5.3-Flash (`FP8-B128` + 5L `DFlash2`)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation for **zai-org/GLM-5.3-Flash** (`FP8-B128` E4M3 official checkpoint + KDA hybrid attention + 5-layer `DFlash2` speculative drafter + growing paged KV) directly from the unmodified official Hugging Face checkpoint across **NVIDIA Blackwell GPUs (`sm_120` RTX)** and **Apple Silicon Macs (`512 GB` M5 Ultra, Metal 4)**.

- **Official Checkpoint:** `glm-5.3-flash-fp8` — [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (`340B` total / `15B` active parameters, `45` layers: `3` dense prefix layers + `42` routed MoE layers with `H=4096`, `I=2048`, `288` routed experts, top-8, clamped SwiGLU `limit=10.0`, `6.75 GiB`/MoE layer).
- **Zero-Conversion Direct HF Loading:** Both the Linux CUDA coordinator and the Apple Silicon Metal 4 worker load the official per-expert split `FP8-B128` safetensors directly with `0-ULP` Metal 4 tuned kernels (`tuning/apple_m5_ultra_fp8.json`) and exact FP32 routed+shared combine on CUDA.
- **High-Acceptance `DFlash2` Speculative Decoding:** The 5-layer `DFlash2` drafter (`block=8`, `0.93 GiB` on device) achieves **`76.0–80.4%` acceptance** across code, math, and prose, doubling `C=1` decode throughput (`1.87×–1.97×`) with `7/7` SHA-256 bit-exact output parity against `--no-drafts`.

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with `DFlash2` (`block=8`), growing paged KV (`TF_KV_PAGES=on`, `512` tokens/page, `6.38 MiB`/page), Metal 4 `0-ULP` FP8 tuned kernels (`89.88%` synthetic / `83.4–97.2%` live DRAM efficiency), pre-armed spin-wait decode (`75.1–163.2 µs` hop overhead), `0.00 MB` macOS Δswap, `7/7` SHA-256 bit-exact `DFlash2 ON == OFF` parity, and exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & KV | C=1 (`DFlash2` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **sim-1× RTX 5090** (`31.8 GiB` cap) + **512 GB M5 Ultra** (`100GbE`) | `K=3`, Paged KV | **57.04** / 29.02 tok/s (`1.97×`) | `60.1 / 77.6 /` **84.4** | `549` / `594 tok/s` | **3.412s** / **2.490s** | `30.65 GiB` / `284.08 GiB` | [JSON](../../benchmarks/receipts/glm53_flash_fp8_sim5090_m5ultra512.json) |
| **1× RTX PRO 6000** (`96 GiB`) + **512 GB M5 Ultra** (`100GbE`) | `K=12`, Paged KV | **68.17** / 36.37 tok/s (`1.87×`) | `75.8 /` **96.9** `/ 73.7` | `655` / `721 tok/s` | **2.827s** / **2.060s** | `92.04 GiB` / `223.32 GiB` | [JSON](../../benchmarks/receipts/glm53_flash_fp8_1x6000_m5ultra512.json) |

- **Single `32 GiB` GPU + `512 GB` Mac Studio:** At `K=3` (all 3 dense prefix layers + attention/KDA/shared experts + `DFlash2` local on GPU = `30.65 GiB` peak VRAM, `42` routed MoE layers = `284.08 GiB` wired on Mac), `GLM-5.3-Flash` sustains **`57.04 tok/s` `C=1`** (`60.52` code, `62.34` math) and **`84.40 tok/s` `C=8` aggregate**.
- **Scaling to `1× RTX PRO 6000` (`96 GiB`):** Raising `K=3 → K=12` (`92.04 GiB` peak VRAM, `223.32 GiB` Mac wired) lifts `C=1` to **`68.17 tok/s`** (`71.66` code), `C=4` to **`96.94 tok/s`**, and `32K` cold prefill to **`720.61 tok/s`** (`2.06s` warm TTFT) at **`75.1 µs` hop overhead** and **`97.19%` live Metal DRAM efficiency**.
- *Warm TTFT & `C=8` concurrency note:* Warm prefix-cache snapshots align on KDA page boundaries (`6,144` cached tokens on the `7,849`-token `8K` prompt), yielding `2.06–3.41s` warm TTFT (`6–17×` faster than cold) with exact `cold == warm` parity. On `1× RTX PRO 6000 (K=12)`, peak batch throughput occurs at `C=4` (`96.94 tok/s`; `C=8` is `73.7 tok/s` under tight `92.04 GiB` VRAM headroom).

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
