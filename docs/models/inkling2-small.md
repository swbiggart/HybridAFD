# Inkling-2-Small (`NVFP4 + MXFP8` MoE, `1M` Context)

HybridAFD `v0.3.0` brings **Inkling-2-Small** (`363.27 GiB` weights, `48` layers, `384` routed experts, top-8, `40` NVFP4 layers `L0..L39` + `8` MXFP8 boundary layers `L40..L47`, bundled 5-layer DSpark drafter, `1,048,576`-token context) to single-GPU and dual-GPU Blackwell + Apple Silicon workstations.

- **Official Checkpoint:** `inkling2-small-nvfp4` — `363.27 GiB` total (`40` NVFP4 layers at `~6.45 GiB`/layer + `8` MXFP8 boundary layers `L40..L47` at `11.75 GiB`/layer, bundled 5L DSpark, `32 KiB/tok` global KV across 8 global-attention layers).
- **Dual-Mac `2× 256 GB` Unlock (`EP=2` + `2× RTX PRO 6000` PCIe P2P):** Placing all 8 MXFP8 boundary layers (`L40..L47`) plus `L0..L3` locally across `2× RTX PRO 6000` via peer-to-peer GPU MoE keeps the remaining `36` pure-NVFP4 layers split cleanly across `2× 256 GB` Mac Studios (`116.0 GiB`/Mac `<= 215 GiB` wired cap) over `4× Thunderbolt 5 RDMA` with a fused FP32 `EP=2` Metal combine kernel.
- **Single-GPU `32 GiB` RTX 5090 + `512 GB` Mac Studio (`K=0`):** Offloading all 48 MoE layers (including all 8 MXFP8 boundary layers via HybridAFD's Metal 4 NAX `MXFP8` codec) leaves `31.58 GiB` peak VRAM on `sim-1× RTX 5090` (`<= 31.8 GiB` cap).

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with bundled 5-layer DSpark speculative decoding (`block=8`), Metal 4 NAX `NVFP4`/`MXFP8` prefill, adaptive hop-latency optimization, 0 MB macOS swap growth (`0.00 MB` Δswap), `7/7` SHA-256 bit-exact `DSpark ON == OFF` parity, and bit-exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & Context | C=1 (`DSpark` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **2× RTX PRO 6000** (`192 GiB`, P2P) + **2× 256 GB M5 Ultra** (`4× TB5 RDMA EP=2`, `100GbE`) | `mask=0-3,40-47`, `262K × 4` | **46.85** / 28.02 tok/s (`1.67×`) | `51.4 / 57.3 /` **57.7** | `561` / `639 tok/s` | **0.242s** / **0.247s** | `179.93 GiB` (`89.29 + 90.64`) / `116.0 GiB`/Mac | [JSON](../../benchmarks/receipts/inkling2_small_nvfp4_2x6000_2xm5ultra256_rdma.json) |
| **sim-1× RTX 5090** (`31.8G` cap) + **512 GB M5 Ultra** (`440G` cap, `100GbE`) | `K=0`, `131K × 2` | **40.50** / 27.03 tok/s (`1.50×`) | `41.3 / 42.3 /` **43.9** | `554` / `689 tok/s` | **0.270s** / **0.301s** | `31.58 GiB` / `350.84 GiB` | [JSON](../../benchmarks/receipts/inkling2_small_nvfp4_sim5090_m5ultra512.json) |

---

## Quick Start

```bash
# 1. Plan an offline split (zero SSH, read-only)
./hybridafd plan --model inkling2-small-nvfp4 --vram 32 --mac-ram 512 --json
./hybridafd plan --model inkling2-small-nvfp4 --vram 192 --gpus 2 --mac-ram 256 --mac-count 2 --json

# 2. Single-GPU 32 GiB RTX 5090 + 512 GB Mac Studio (K=0, zero slicing needed)
sudo sysctl iogpu.wired_limit_mb=0
./hybridafd worker --model inkling2-small-nvfp4 --weights ~/models/Inkling-2-Small --local-layers 0 --port 29950
./hybridafd serve --model inkling2-small-nvfp4 --weights /srv/models/Inkling-2-Small --local-layers 0 --context 131072 --parallel 2 --worker <MAC_IP>:29950

# 3. Dual-GPU 2x RTX PRO 6000 (P2P) + 2x 256 GB Mac Studio (4x TB5 RDMA EP=2)
# Mac Rank 1 (peer):
./hybridafd worker --model inkling2-small-nvfp4 --weights ~/models/Inkling-2-Small --local-layer-mask 0-3,40-47 --ep-world 2 --ep-rank 1 --port 29950
# Mac Rank 0 (primary):
./hybridafd worker --model inkling2-small-nvfp4 --weights ~/models/Inkling-2-Small --local-layer-mask 0-3,40-47 --ep-world 2 --ep-rank 0 --rdma-peer <RANK1_TB5_IP> --port 29950
# Linux 2x RTX PRO 6000 coordinator:
TF_AFD_PEER_GPU=1 TF_AFD_PEER_LAYER_MASK=1-3,42-47 ./hybridafd serve --model inkling2-small-nvfp4 --weights /srv/models/Inkling-2-Small --local-layer-mask 0-3,40-47 --context 131072 --parallel 2 --worker <RANK0_IP>:29950
```
