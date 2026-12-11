# Amazon Ergo 1.1T (`MXFP4` ReLU² MoE + `Ergo-dspark`, `1M` Context)

HybridAFD `v0.3.0` brings **Amazon Ergo 1.1T** (`583.0 GiB` total weights, `55B` active parameters, `64` layers: `L0` dense + `63` routed MoE layers with `256` experts, top-8, non-gated `ReLU²` `MXFP4` + per-expert output RMSNorm, `3:1` hybrid local SWA-512 + global NoPE attention, external 5-layer `Ergo-dspark` drafter, `1,048,576`-token paged global KV cache) to dual-GPU Blackwell + Apple Silicon workstations.

- **Official Checkpoint:** `ergo-1.1t-mxfp4` — [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) (`MXFP4`, `583.0 GiB` total, `8.508 GiB`/MoE layer, `37.0 GiB` coordinator base, `64 KiB/tok` global KV across 16 global-attention layers).
- **Official Drafter:** [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) (`5`-layer Qwen3-GQA, `6.04 GiB`, adaptive `block=8`).
- **Why HybridAFD Matters for 1.1T:** At `583 GiB` total weights, Amazon Ergo 1.1T exceeds every single workstation GPU (`96 GiB`) and every single `512 GB` Mac (`440 GiB` wired cap). HybridAFD keeps `K=16` local layers on `2× RTX PRO 6000` (`192 GiB`) + `48` remote layers (`409.38 GiB` wired, `0.00 MB` swap) on `1× 512 GB` M5 Ultra, or splits `55` remote layers across `2× 512 GB` M5 Ultras (`235.36 GiB`/Mac via `4× Thunderbolt 5 RDMA EP=2`) to unlock a pooled **`1,136,128`-token (`1M+`) paged global KV pool** shared across `8` concurrent slots (`1.45×` higher `C=8` throughput; longest live-verified prompt `39,585` tokens).

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with adaptive 5-layer `Amazon-FMR/Ergo-dspark` speculative decoding (`block=8`), 8× GQA-grouped global split-KV decode attention, Metal 4 NAX `MXFP4` prefill with exact `8192×4096` `ergo` tuning (`88.6%` of M5 Ultra memcpy floor, `0-ULP`), 0 MB macOS swap growth (`0.00 MB` Δswap), `7/7` SHA-256 bit-exact `Ergo-dspark ON == OFF` parity within each split, and bit-exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & Context | C=1 (`Ergo-dspark` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **2× RTX PRO 6000** (`192 GiB`, TP=2) + **2× 512 GB M5 Ultra** (`4× TB5 RDMA EP=2`, `100GbE`) | `K=9`, `1M` paged KV pool, `8` slots | **40.64** / 18.85 tok/s (`2.16×`) | `42.5 / 55.8 /` **70.9** | `249` / `255 tok/s` | **0.160s** / **0.276s** | `187.35 GiB` (`93.86 + 93.49`) / `235.36 GiB`/Mac | [JSON](../../benchmarks/receipts/workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json) |
| **2× RTX PRO 6000** (`192 GiB`, TP=2) + **1× 512 GB M5 Ultra** (`100GbE`) | `K=16`, `131K` paged KV pool, `8` slots | **33.49** / 17.32 tok/s (`1.93×`) | `34.5 / 41.4 /` **48.8** | `198` / `243 tok/s` | **0.147s** / **0.274s** | `187.41 GiB` (`93.89 + 93.52`) / `409.38 GiB` | [JSON](../../benchmarks/receipts/workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json) |

- **Dual-Mac `EP=2` Scaling:** Adding a second `512 GB` M5 Ultra over `4× Thunderbolt 5 RDMA` raises `C=8` aggregate throughput from **`48.79 → 70.89 tok/s`** (`1.45×`), increases `C=4` from **`41.36 → 55.79 tok/s`** (`1.35×`), and unlocks **`8×` longer context (`131K → 1M` paged KV pool: `1,136,128` tokens shared across `8` slots)** while reducing wired memory per Mac from `409.38 GiB` to `235.36 GiB`.
- **Peak Code Speed:** On `code` prompts, `Ergo-dspark` reaches **`45.88 tok/s`** pooled (`K=9`, `2.43×` over undrafted `18.88 tok/s`) and **`40.73 tok/s`** (`K=16`), SHA-256 bit-exact on all `7/7` prompts.

---

## Quick Start

```bash
# 1. Plan an offline split (zero SSH, read-only)
./hybridafd plan --model ergo-1.1t-mxfp4 --vram 192 --gpus 2 --mac-ram 512 --json
./hybridafd plan --model ergo-1.1t-mxfp4 --vram 192 --gpus 2 --mac-ram 512 --mac-count 2 --context 1048576 --slots 1 --json

# 2. Slice role-specific GPU + Mac shards for Single-Mac (K=16) or Dual-Mac EP=2 (K=9)
python3 slicer/prepare_ergo.py --src /srv/models/Ergo --out /srv/models/ergo-gpu-k16 --role gpu --start-layer 16 --dspark-dir /srv/models/Ergo-dspark
python3 slicer/prepare_ergo.py --src ~/models/Ergo --out ~/models/ergo-mac-ep1 --role mac --start-layer 16 --ep-world 1 --ep-rank 0

# Dual-Mac EP=2 (K=9, 1M paged KV):
python3 slicer/prepare_ergo.py --src /srv/models/Ergo --out /srv/models/ergo-gpu-k9 --role gpu --start-layer 9 --dspark-dir /srv/models/Ergo-dspark
python3 slicer/prepare_ergo.py --src ~/models/Ergo --out ~/models/ergo-mac-ep2-r0 --role mac --start-layer 9 --ep-world 2 --ep-rank 0
python3 slicer/prepare_ergo.py --src ~/models/Ergo --out ~/models/ergo-mac-ep2-r1 --role mac --start-layer 9 --ep-world 2 --ep-rank 1

# 3. Single-Mac 512 GB M5 Ultra + 2x RTX PRO 6000 (K=16, 131K ctx)
sudo sysctl iogpu.wired_limit_mb=0
./hybridafd worker --model ergo-1.1t-mxfp4 --weights ~/models/ergo-mac-ep1 --local-layers 16 --port 29950
./hybridafd serve --model ergo-1.1t-mxfp4 --weights /srv/models/ergo-gpu-k16 --local-layers 16 --gpus 2 --context 131072 --parallel 8 --worker <MAC_IP>:29950

# 4. Dual-Mac 2x 512 GB M5 Ultra (4x TB5 RDMA EP=2) + 2x RTX PRO 6000 (K=9, 1M ctx)
./hybridafd worker --model ergo-1.1t-mxfp4 --weights ~/models/ergo-mac-ep2-r1 --local-layers 9 --ep-world 2 --ep-rank 1 --port 29950
./hybridafd worker --model ergo-1.1t-mxfp4 --weights ~/models/ergo-mac-ep2-r0 --local-layers 9 --ep-world 2 --ep-rank 0 --rdma-peer <RANK1_TB5_IP> --port 29950
./hybridafd serve --model ergo-1.1t-mxfp4 --weights /srv/models/ergo-gpu-k9 --local-layers 9 --gpus 2 --context 1048576 --parallel 8 --worker <RANK0_IP>:29950
```
