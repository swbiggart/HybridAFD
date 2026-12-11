# Nemotron-3-Super-120B-A12B (`NVFP4` LatentMoE + Native `MTP`)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation **and single-machine `--standalone` serving** for NVIDIA's **Nemotron-3-Super-120B-A12B** hybrid `Mamba-2 + GQA + LatentMoE` architecture (`88` backbone layers: `40` Mamba-2, `8` GQA, `40` LatentMoE with `512` routed experts, top-22, `1024` latent MoE width, `1M` max context, and bundled **Native MTP** speculative drafter) across **NVIDIA Blackwell GPUs (`sm_120` RTX + `sm_121` DGX Spark)** and **Apple Silicon Macs (`48 GB`–`512 GB`, Metal 4)**.

- **Official Checkpoint:** `nemotron-3-super-120b-nvfp4` — [`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) (`NVFP4`, `75.0 GiB` total, `1.477 GiB`/MoE layer, `12.1 GiB` coordinator base).
- **Bundled Native MTP Speculative Drafter:** Runs the checkpoint's native multi-token prediction heads (`block=4`, `verify_width=5`, `1.5 GiB` weights + `3.5 GiB` workspace at 8 slots, TP-sharded across multi-GPU setups) for **`1.97×–2.11×`** `C=1` decode speedup with **`7/7` SHA-256 bit-exact** `MTP ON == OFF` parity across every certified profile.
- **Asymmetric Coordinator-Worker `TP=2` (`--local-layers K0 --rank1-local-layers K1`):** On `2× 32 GiB` GPUs paired with a `48–96 GB` Mac, Rank 0 holds backbone/KV/MTP + `0..K0-1` TP-sharded MoE while Rank 1 holds `0..K0-1` TP-sharded MoE plus exclusive `K0..K1-1` MoE layers — shrinking Mac residency to just **`19.80 GiB` wired**.
- **Lossless `1024`-Wide Latent Wire:** Transports compact `2,224 B` request / `2,048 B` response lossless BF16 latent vectors per token over standard `2.5GbE` or `10GbE` TCP.

---

## Certified `v0.3.0` Profiles

All profiles below are certified on the locked `v0.3.0` engine with Metal 4 NAX prefill, two-lane AFD pipeline + adaptive hop-latency optimization, 0 MB macOS swap growth (`0.00 MB` Δswap), `7/7` SHA-256 bit-exact Native MTP `ON == OFF` parity, and `2/2` bit-exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split | Context | C=1 (`MTP` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | 32K Warm TTFT | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---:|---|---|
| **SIM 1× RTX 5090** (`31.8 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`) | `K=21` (`9L` local / `31L` remote) | `4× 45K` | **114.01** / 57.92 tok/s (`1.97×`) | `136.4 /` **156.6** `/ 151.6` | `2,853` / `2,964 tok/s` | **0.156s** | `31.68 GiB` / `46.38 GiB` | [JSON](../../benchmarks/receipts/nemotron3_super_nvfp4_sim5090_m5ultra96.json) |
| **SIM 2× RTX 5090** (`63.6 GiB`, asym-TP2) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`) | `K0=33 / K1=61` (`27L` local / `13L` remote) | `8× 45K` | **139.17** / 69.63 tok/s (`2.00×`) | `160.9 / 189.6 /` **230.4** | `2,122` / `2,088 tok/s` | **0.084s** | `31.74 + 31.57 GiB` / `19.80 GiB` | [JSON](../../benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json) |

---

## Single-Machine `--standalone` Baselines & Speedup

| Standalone Host | C=1 Decode (`MTP` / OFF) | `C=2 / 4 / 8` | 8K / 32K Cold Prefill | 32K Warm TTFT | Peak Memory | Baseline JSON |
|---|---:|---:|---:|---:|---:|---|
| **1× RTX PRO 6000 (`96 GiB`, `128K`)** (`--standalone`, CUDA) | **183.40** / 87.09 tok/s (`2.11×`) | `226.2 / 333.0 /` **426.4** | `5,329` / `5,593 tok/s` | `0.074s` | `85.70 GiB` | [JSON](../../benchmarks/baselines/standalone_rtx6000_96g_nemotron3_super_nvfp4.json) |
| **512 GB Apple M5 Ultra** (`--standalone`, Metal 4 NAX) | **55.33 tok/s** | `83.8 / 116.8 /` **145.5** | `1,718` / `1,684 tok/s` | `0.135s` | `78.50 GiB` | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_nemotron3_super_nvfp4.json) |

- Adding **SIM 1× RTX 5090** (`31.8 GiB`) to a **`96 GB+` M5 Ultra** (`46.38 GiB` Mac wired <= `78.0 GiB` cap) delivers **`2.06×`** `C=1` decode (`55.33 → 114.01 tok/s`), **`1.34×`** `C=4` aggregate throughput (`116.8 → 156.6 tok/s`), and **`1.76×`** faster `32K` cold prefill (`1,684 → 2,964 tok/s`) while using `41%` less Mac unified RAM.
- Adding **SIM 2× RTX 5090** (`31.8 GiB/GPU`, asym-TP2) to a **`96 GB+` M5 Ultra** delivers **`2.52×`** `C=1` decode (`55.33 → 139.17 tok/s`) and **`1.58×`** `C=8` aggregate throughput (`145.5 → 230.4 tok/s`) at just `19.80 GiB` Mac wired.

---

## Quick Start

```bash
# 1. Plan an offline split (zero SSH, read-only)
./hybridafd plan --preset 1x-rtx5090-96g-nemotron
./hybridafd plan --preset 2x-rtx5090-96g-nemotron

# 2. Download role-specific shards
./hybridafd download --model nemotron-3-super-120b-nvfp4 --role mac --local-layers 21 --dir ~/models/nemotron-mac
./hybridafd download --model nemotron-3-super-120b-nvfp4 --role gpu --local-layers 21 --dir /srv/models/nemotron-gpu

# 3. Start Mac Metal 4 worker (Terminal 1) and Linux CUDA coordinator (Terminal 2)
sudo sysctl iogpu.wired_limit_mb=0
./hybridafd worker --model nemotron-3-super-120b-nvfp4 --weights ~/models/nemotron-mac --local-layers 21
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model nemotron-3-super-120b-nvfp4 \
  --weights /srv/models/nemotron-gpu --local-layers 21 --parallel 4 --context 36864 --worker <MAC_LAN_IP>:29950
```
