# Inkling-2-Mini (`NVFP4 + MXFP8` Looped MoE, `1M` Context)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation **and single-machine `--standalone` serving** for **Inkling-2-Mini** (`18.8 GiB` weights, `24` physical layers with a `3×` looped core = `48` visits, `256` routed experts, top-8, mixed `NVFP4` + `MXFP8` boundary layers `L20..L23`, bundled 3-layer DSpark drafter, `1,048,576`-token context) across **NVIDIA Blackwell GPUs (`sm_120` RTX)** and **Apple Silicon Macs (`32 GB`–`512 GB`, Metal 4)**.

- **Official Checkpoint:** `inkling2-mini-nvfp4` — `18.8 GiB` total (`20` NVFP4 layers + `4` MXFP8 boundary layers `L20..L23`, bundled 3L DSpark, `16 KiB/tok` global KV across 8 global-attention visits).
- **Why HybridAFD Matters at `1M` Context:** Standalone `131K × 4` requires `41.76 GiB` VRAM (exceeding `32 GiB` RTX 5090), and `1M × 2` context adds `64 GiB` of KV cache plus weights (exceeding `96 GiB` on a single RTX PRO 6000). Offloading `7` boundary MoE layers to a Mac over Ethernet frees GPU VRAM for full `131K`–`1M` context while keeping the hot looped core on CUDA.

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with bundled 3-layer DSpark speculative decoding, Metal 4 NAX prefill, 0 MB macOS swap growth (`0.00 MB` Δswap), `0` Metal mid-pass reserve overflows (`R=7` remote layers warms Metal 4's 64-slot command-buffer ring cleanly during boot), `7/7` SHA-256 bit-exact `DSpark ON == OFF` parity, and bit-exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & Context | C=1 (`DSpark` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **sim-1× RTX 5090** (`31.8G` cap) + **sim-96 GB M5 Ultra** (`78G` cap, `100GbE`) | `mask=0-16`, `131K × 3` | **97.13** / 60.65 tok/s (`1.60×`) | `119.5 /` **133.0** `/ 129.8` | `1,224` / `1,469 tok/s` | **0.126s** / **0.179s** | `29.73 GiB` / `5.81 GiB` | [JSON](../../benchmarks/receipts/inkling2_mini_nvfp4_sim5090_m5ultra96.json) |
| **1× RTX PRO 6000** (`96 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `100GbE`) | `mask=5-17,20-23`, `1M × 2` | **92.80** / 63.26 tok/s (`1.47×`) | `115.7 / 117.6 /` **121.6** | `1,425` / `1,504 tok/s` | **0.142s** / **0.149s** | `92.34 GiB` / `4.03 GiB` | [JSON](../../benchmarks/receipts/inkling2_mini_nvfp4_1x6000_m5ultra96_1m.json) |

---

## Single-Machine `--standalone` Baselines & Speedup

| Standalone Host | Context & Slots | C=1 (`DSpark` / OFF) | `C=2 / 4 / 8` | 8K / 32K Cold Prefill | 32K Warm TTFT | Peak Memory | Baseline JSON |
|---|---|---:|---:|---:|---:|---:|---|
| **1× RTX PRO 6000** (`96 GiB`, `--standalone`) | `131K × 4` | **104.56** / 70.95 tok/s (`1.47×`) | `134.5 / 172.6 /` **175.2** | `1,407` / `1,444 tok/s` | **0.050s** | `41.76 GiB` | [JSON](../../benchmarks/baselines/standalone_rtx6000_96g_inkling2_mini_nvfp4.json) |
| **Apple M5 Ultra** (`--standalone`, Metal 4 NAX) | `131K × 4` | **61.43** / 39.09 tok/s (`1.57×`) | `75.3 /` **115.2** `/ 102.9` | `1,014` / `890 tok/s` | **0.288s** | `19.22 GiB` | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_inkling2_mini_nvfp4.json) |

- Adding **sim-1× RTX 5090** (`31.8 GiB` cap) delivers **`1.58×`** faster `C=1` decode (`61.43 → 97.13 tok/s`) and **`1.65×`** faster `32K` cold prefill (`890 → 1,469 tok/s`) than standalone Apple M5 Ultra while fitting `131K × 3` inside `29.73 GiB` VRAM (a workload that OOMs standalone `32 GiB` RTX 5090).
- Adding **1× RTX PRO 6000** (`96 GiB`) + Mac unlocks **`1M × 2` context** at **`92.80 tok/s`** (`1.51×` standalone Mac) with `4.03 GiB` wired on Mac and a GPU-resident `3.24 GiB` prompt cache (`0.49 GiB` host RSS).

---

## Quick Start

```bash
# 1. Plan an offline split (zero SSH, read-only)
./hybridafd plan --model inkling2-mini-nvfp4 --vram 32 --mac-ram 96 --json
./hybridafd plan --model inkling2-mini-nvfp4 --vram 96 --mac-ram 96 --context 1048576 --slots 2 --json

# 2. Or launch single-machine --standalone (Mac 32 GB+ or 1x CUDA GPU 48 GiB+)
./hybridafd serve --model inkling2-mini-nvfp4 --weights ~/models/Inkling-2-Mini --standalone --context 131072 --parallel 4

# 3. HybridAFD split: Mac Metal 4 worker (Terminal 1) + Linux CUDA coordinator (Terminal 2)
#    `mask=0-16` keeps R=7 remote layers (L17..23, including MXFP8 L20..23) so Metal 4's 64-slot
#    ring warms cleanly at boot (`--start-layer 0` and `TF_AFD_ALLOW_REMOTE_MXFP8=1` are set automatically).
sudo sysctl iogpu.wired_limit_mb=0
./hybridafd worker --model inkling2-mini-nvfp4 --weights ~/models/inkling2-mini --local-layer-mask 0-16 --port 29950
./hybridafd serve --model inkling2-mini-nvfp4 --weights /srv/models/inkling2-mini --local-layer-mask 0-16 --context 131072 --parallel 3 --worker <MAC_IP>:29950

# 4. 1M x 2 context on 1x RTX PRO 6000 (96 GiB) + 96 GB+ Mac with GPU-resident prompt cache (0.49 GiB host RSS):
./hybridafd worker --model inkling2-mini-nvfp4 --weights ~/models/inkling2-mini --local-layer-mask 5-17,20-23 --port 29950
TF_INKLING2_HOST_SNAPS=0 ./hybridafd serve --model inkling2-mini-nvfp4 --weights /srv/models/inkling2-mini --local-layer-mask 5-17,20-23 --context 1048576 --parallel 2 --worker <MAC_IP>:29950
```
