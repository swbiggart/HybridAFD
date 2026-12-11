# MiniMax-M3 (`NVFP4` Exact MoE)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation **and single-machine `--standalone` serving** for **MiniMax-M3** (`NVFP4`, `456B` total / `15B` active parameters, `232.9 GiB` total weights, `60` layers, `128` routed experts, top-4, `3.80 GiB`/MoE layer, shared growing paged BF16 KV cache, and exact `B=32` copy-rewrite verification) across **NVIDIA Blackwell GPUs (`sm_120` RTX)** and **Apple Silicon Macs (`96 GB`–`512 GB`, Metal 4)**.

- **Official Checkpoint:** `minimax-m3-nvfp4` — [`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) (`NVFP4`, `232.9 GiB` total, `3.80 GiB`/layer, `16.0 GiB` coordinator base, shared growing paged BF16 KV pool with zero-copy prefix deduplication).
- **Unlocking `96 GB` & `256 GB` Macs:** Standalone MiniMax-M3 requires `254.0 GiB` peak unified memory (exceeding both `96 GB` and `256 GB` Macs). HybridAFD splits local layers onto `1× RTX 5090`, `1× RTX PRO 6000`, or `2× RTX PRO 6000` so the model runs cleanly with 0 MB macOS swap growth (`0.00 MB` Δswap) on `256 GB` Mac Studios (`K=17`, `163.92 GiB` wired) and `96 GB` M5 Ultra Macs (`K=40`, `76.60 GiB` wired).

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with 6-layer `nvidia/MiniMax-M3-DSpark` speculative decoding (`block=8`, shared `lm_head`), shared growing paged KV + two-lane AFD pipeline + adaptive hop-latency optimization, Metal 4 NAX prefill, 0 MB macOS swap growth (`0.00 MB` Δswap), `7/7` SHA-256 bit-exact `DSpark ON == OFF` parity, and bit-exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split & Slots | C=1 (`DSpark` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | Warm TTFT (`8K` / `32K`) | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`) + **sim-256 GB M5 Ultra** (`215G` cap, `100GbE`) | `K=17`, Paged KV | **42.27** / 29.49 tok/s (`1.43×`) | `53.2 / 68.2 /` **87.3** | `796` / `822 tok/s` | **0.343s** / **0.498s** | `89.90 GiB` / `163.92 GiB` | [JSON](../../benchmarks/receipts/minimax_m3_nvfp4_1x6000_maxq_256g.json) |
| **2× RTX PRO 6000** (`192 GiB`, TP=2) + **sim-96 GB M5 Ultra** (`78G` cap, `100GbE`) | `K=40`, Paged KV | **77.77** / 40.79 tok/s (`1.91×`) | `78.9 / 104.5 /` **116.6** | `1,091` / `1,131 tok/s` | **0.310s** / **0.384s** | `91.0 + 91.0 GiB` / `76.60 GiB` | [JSON](../../benchmarks/receipts/minimax_m3_nvfp4_2x6000_m5ultra96.json) |

---

## Single-Machine `--standalone` Baseline & Speedup

| Standalone Mac Host | C=1 Decode | `C=2 / 4 / 8` | 8K / 32K Cold Prefill | 32K Warm TTFT | Peak Memory | Baseline JSON |
|---|---:|---:|---:|---:|---:|---|
| **512 GB Apple M5 Ultra** (`--standalone`, Metal 4 NAX) | **35.96 tok/s** | `44.9 / 55.2 /` **61.6** | `1,154` / `1,175 tok/s` | `0.453s` | `254.0 GiB` | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_minimax_m3_nvfp4.json) |

- Adding **1× RTX PRO 6000** (`96 GiB`) with Paged KV + `6L MiniMax-M3-DSpark` delivers **`1.18×`** faster `C=1` decode (`35.96 → 42.27 tok/s`) and **`1.42×`** `C=8` aggregate throughput (`61.62 → 87.28 tok/s`, **`+56%`** over pre-paged KV) while unlocking `256 GB` Macs (`163.92 GiB` wired).
- Adding **2× RTX PRO 6000** (`192 GiB`, TP=2) with Paged KV + `6L MiniMax-M3-DSpark` delivers **`2.16×`** faster `C=1` decode (`35.96 → 77.77 tok/s`) and **`1.89×`** `C=8` aggregate throughput (`61.62 → 116.60 tok/s`, **`+35.6%`** over pre-paged KV) while unlocking **`96 GB` M5 Ultra** Macs (`76.60 GiB` wired <= `78 GiB` cap).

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
