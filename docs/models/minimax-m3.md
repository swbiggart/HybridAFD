# MiniMax-M3 (`NVFP4` Exact MoE)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation **and single-machine `--standalone` serving** for **MiniMax-M3** (`NVFP4`, `232.9 GiB` total weights, `62` layers, `256` routed experts, top-4, `3.80 GiB`/MoE layer, exact non-paged BF16 KV cache, and exact `B=32` copy-rewrite verification) across **NVIDIA Blackwell GPUs (`sm_120` RTX)** and **Apple Silicon Macs (`128 GB`–`512 GB`, Metal 4)**.

- **Official Checkpoint:** `minimax-m3-nvfp4` — [`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) (`NVFP4`, `232.9 GiB` total, `3.80 GiB`/layer, `16.0 GiB` coordinator base, `4.5 GiB` per `32K` non-paged BF16 KV slot).
- **Unlocking `96 GB` & `256 GB` Macs:** Standalone MiniMax-M3 requires `254.0 GiB` peak unified memory (exceeding both `96 GB` and `256 GB` Macs). HybridAFD splits local layers onto `1× RTX 5090`, `1× RTX PRO 6000`, or `2× RTX PRO 6000` so the model runs cleanly with 0 MB macOS swap growth (`0.00 MB` Δswap) on `256 GB` Mac Studios (`K=17`, `163.93 GiB` wired) and `96 GB` M5 Ultra Macs (`K=40`, `76.60 GiB` wired).

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with 6-layer `nvidia/MiniMax-M3-DSpark` speculative decoding (`block=8`, shared `lm_head`), Metal 4 NAX prefill, 64-token warm prefix-cache granularity, 0 MB macOS swap growth (`0.00 MB` Δswap), `7/7` SHA-256 bit-exact `DSpark ON == OFF` parity, and bit-exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & Slots | C=1 (`DSpark` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`) + **sim-256 GB M5 Ultra** (`215G` cap, `100GbE`) | `K=17`, `2× 33K` | **49.30** / 29.13 tok/s (`1.69×`) | `53.4 / 55.8 /` **55.8** | `924` / `942 tok/s` | **0.283s** / **0.401s** | `89.90 GiB` / `163.93 GiB` | [JSON](../../benchmarks/receipts/minimax_m3_nvfp4_1x6000_maxq_256g.json) |
| **2× RTX PRO 6000** (`192 GiB`, TP=2) + **sim-96 GB M5 Ultra** (`78G` cap, `100GbE`) | `K=40`, `2× 32K` | **75.74** / 41.12 tok/s (`1.84×`) | `80.9 / 85.6 /` **86.0** | `1,022` / `1,145 tok/s` | **0.230s** / **0.364s** | `91.0 + 91.0 GiB` / `76.60 GiB` | [JSON](../../benchmarks/receipts/minimax_m3_nvfp4_2x6000_m5ultra96.json) |

---

## Single-Machine `--standalone` Baseline & Speedup

| Standalone Mac Host | C=1 Decode | `C=2 / 4 / 8` | 8K / 32K Cold Prefill | 32K Warm TTFT | Peak Memory | Baseline JSON |
|---|---:|---:|---:|---:|---:|---|
| **512 GB Apple M5 Ultra** (`--standalone`, Metal 4 NAX) | **36.29 tok/s** | `46.2 / 55.9 /` **56.1** | `1,157` / `1,203 tok/s` | `0.433s` | `254.0 GiB` | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_minimax_m3_nvfp4.json) |

- Adding **1× RTX PRO 6000** (`96 GiB`) with `6L MiniMax-M3-DSpark` delivers **`1.36×`** faster `C=1` decode than standalone `512 GB M5 Ultra` (`36.29 → 49.30 tok/s`) while unlocking `256 GB` Macs (`163.93 GiB` wired).
- Adding **2× RTX PRO 6000** (`192 GiB`, TP=2) with `6L MiniMax-M3-DSpark` delivers **`2.09×`** faster `C=1` decode (`36.29 → 75.74 tok/s`, `91.4 tok/s` on math) and **`1.53×`** `C=8` aggregate throughput (`56.2 → 86.0 tok/s`) while unlocking **`96 GB` M5 Ultra** Macs (`76.60 GiB` wired <= `78 GiB` cap).

---

## Quick Start

```bash
# 1. Plan an offline split (zero SSH, read-only)
./hybridafd plan --preset 1x-rtx5090-256g-minimax-m3
./hybridafd plan --preset 1x-rtx6000-256g-minimax-m3
./hybridafd plan --preset 2x-rtx6000-96g-minimax-m3

# 2. Download role-specific shards
./hybridafd download --model minimax-m3-nvfp4 --role mac --local-layers 18 --dir ~/models/minimax-m3-mac
./hybridafd download --model minimax-m3-nvfp4 --role gpu --local-layers 18 --dir /srv/models/minimax-m3-gpu

# 3. Start Mac Metal 4 worker (Terminal 1) and Linux CUDA coordinator (Terminal 2)
sudo sysctl iogpu.wired_limit_mb=0
./hybridafd worker --model minimax-m3-nvfp4 --weights ~/models/minimax-m3-mac --local-layers 18
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model minimax-m3-nvfp4 \
  --weights /srv/models/minimax-m3-gpu --local-layers 18 --worker <MAC_LAN_IP>:29950
```
