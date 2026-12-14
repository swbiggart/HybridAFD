# Nemotron-3-Super-120B-A12B (`NVFP4` LatentMoE + Native `MTP`)

HybridAFD `v0.3.0` adds full Attention-FFN Disaggregation **and single-machine `--standalone` serving** for NVIDIA's **Nemotron-3-Super-120B-A12B** hybrid `Mamba-2 + GQA + LatentMoE` architecture (`88` backbone layers: `40` Mamba-2, `8` GQA, `40` LatentMoE with `512` routed experts, top-22, `1024` latent MoE width, `1M` max context, and bundled **Native MTP** speculative drafter) across **NVIDIA Blackwell GPUs (`sm_120` RTX + `sm_121` DGX Spark)** and **Apple Silicon Macs (`48 GB`–`512 GB`, Metal 4)**.

- **Official Checkpoint:** `nemotron-3-super-120b-nvfp4` — [`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) (`NVFP4`, `75.0 GiB` total, `1.477 GiB`/MoE layer, `12.1 GiB` coordinator base).
- **Bundled Native MTP Speculative Drafter:** Runs the checkpoint's native multi-token prediction heads (`block=4`, `verify_width=5`, `1.5 GiB` weights + `3.5 GiB` workspace at 8 slots, TP-sharded across multi-GPU setups) for **`1.93×–2.10×`** `C=1` decode speedup with **`7/7` SHA-256 bit-exact** `MTP ON == OFF` parity across every certified profile.
- **Asymmetric Coordinator-Worker `TP=2` (`--local-layers K0 --rank1-local-layers K1`):** On `2× 32 GiB` GPUs paired with a `48–96 GB` Mac, Rank 0 holds backbone/KV/MTP + `0..K0-1` TP-sharded MoE while Rank 1 holds `0..K0-1` TP-sharded MoE plus exclusive `K0..K1-1` MoE layers — shrinking Mac residency to just **`19.80 GiB` wired**.
- **Lossless `1024`-Wide Latent Wire:** Transports compact `2,224 B` request / `2,048 B` response lossless BF16 latent vectors per token over standard `2.5GbE` or `10GbE` TCP.

---

## Certified `v0.4.0` Profiles

All profiles below are certified on the `v0.4.0` engine with Metal 4 NAX prefill, two-lane AFD pipeline + adaptive hop-latency optimization, 0 MB macOS swap growth (`0.00 MB` Δswap), `7/7` SHA-256 bit-exact Native MTP `ON == OFF` parity, and `2/2` bit-exact `8K` + `32K` `cold == warm` prefix-cache verification.

| Hardware & Link | Split | Context | C=1 (`MTP` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill | 32K Warm TTFT | Peak GPU / Mac | Receipt |
|---|---|---:|---:|---:|---:|---:|---|---|
| **SIM 1× RTX 5090** (`31.8 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`) | `K=21` (`9L` local / `31L` remote) | `4× 45K` | **115.29** / 59.62 tok/s (`1.93×`) | `140.3 /` **190.0** `/ 183.5` | `3,039` / `3,085 tok/s` | **0.055s** | `31.62 GiB` / `46.38 GiB` | [JSON](../../benchmarks/receipts/nemotron3_super_nvfp4_sim5090_m5ultra96.json) |
| **SIM 2× RTX 5090** (`63.6 GiB`, asym-TP2) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`) | `K0=33 / K1=61` (`27L` local / `13L` remote) | `8× 45K` | **141.48** / 71.19 tok/s (`1.99×`) | `167.4 / 221.5 /` **274.2** | `2,187` / `2,209 tok/s` | **0.051s** | `31.69 + 31.57 GiB` / `19.80 GiB` | [JSON](../../benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json) |

---

## Single-Machine `--standalone` Baselines & Speedup

| Standalone Host | C=1 Decode (`MTP` / OFF) | `C=2 / 4 / 8` | 8K / 32K Cold Prefill | 32K Warm TTFT | Peak Memory | Baseline JSON |
|---|---:|---:|---:|---:|---:|---|
| **1× RTX PRO 6000 (`96 GiB`, `8× 40K`)** (`--standalone`, CUDA) | **183.62** / 87.29 tok/s (`2.10×`) | `228.9 / 327.5 /` **423.7** | `5,371` / `5,582 tok/s` | `0.041s` | `81.21 GiB` | [JSON](../../benchmarks/baselines/standalone_rtx6000_96g_nemotron3_super_nvfp4.json) |
| **512 GB Apple M5 Ultra** (`--standalone`, Metal 4 NAX) | **55.48 tok/s** | `83.9 / 118.7 /` **146.4** | `1,716` / `1,687 tok/s` | `0.127s` | `76.69 GiB` | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_nemotron3_super_nvfp4.json) |

- Adding **SIM 1× RTX 5090** (`31.8 GiB`) to a **`96 GB+` M5 Ultra** (`46.38 GiB` Mac wired <= `78.0 GiB` cap) delivers **`2.08×`** `C=1` decode (`55.48 → 115.29 tok/s`), **`1.60×`** `C=4` aggregate throughput (`118.7 → 190.0 tok/s`), and **`1.83×`** faster `32K` cold prefill (`1,687 → 3,085 tok/s`) while using `40%` less Mac unified RAM.
- Adding **SIM 2× RTX 5090** (`31.8 GiB/GPU`, asym-TP2) to a **`96 GB+` M5 Ultra** delivers **`2.55×`** `C=1` decode (`55.48 → 141.48 tok/s`) and **`1.87×`** `C=8` aggregate throughput (`146.4 → 274.2 tok/s`) at just `19.80 GiB` Mac wired.

---

## Mixed-Precision `BF16+NVFP4` Sandwich Investigation & Stage 1 KL Go/No-Go Threshold

In `v0.4.0` we also added `u128` bitmask (`--local-layer-mask`) and `BF16+NVFP4` mixed-precision support for Nemotron-3-Super-120B (`247 GiB` full `BF16` teacher vs `75.0 GiB` official `NVFP4`) and evaluated whether promoting `K=2`, `K=12`, or `K=30` LatentMoE layers to `BF16` warrants shipping separate sandwich profiles. **Conclusion: we kept pure official `NVFP4` as the recommended and headline deployment.**

- **Stage 1 KL vs `247 GiB` `BF16` Teacher (`8,098` token positions):** Official Uniform `NVFP4` already sits at **`0.00583` nats** mean KL with **`99.05%` Top-1** agreement against `100%` `BF16`. Promoting `K=2`, `K=12`, `K=26`, or `K=30` LatentMoE layers to `BF16` lowered KL by only **`0.00050–0.00074` nats** (`0.00517` at `K=2`, `0.00509` at `K=12`, `0.00533` at `K=26`, `0.00523` at `K=30`; Top-1 `98.80%–98.99%`).
- **Stage 2 Standard Suite (`IFEval` `n=541`, `GSM8K` `n=250`, `HumanEval+` `n=164`, `MBPP+` `n=378`) vs Uniform `NVFP4`:** Across all `16` paired Holm-corrected exact McNemar comparisons (`K=2` sandwich, `K=12` sandwich, `K=12` prefix, `K=30` sandwich vs Uniform `NVFP4`: `78.19%` IFEval, `97.20%` GSM8K, `88.41%` HumanEval+, `74.60%` MBPP+), zero arms showed statistically significant improvement or degradation (`Holm p >= 0.0625`), while paying a **`-20%` to `-61%`** throughput penalty from BF16 weight bandwidth and larger memory footprints.
- **Resulting Engineering Gate (`bench/estimate_sandwich_mask.py`):** HybridAFD now includes a **Stage 1 KL Go/No-Go headroom check** before promoting mixed-precision sandwich profiles: when uniform quantization already clears `< 0.010` nats baseline KL or a candidate sandwich improves KL by `< 0.002` nats, `estimate_sandwich_mask.py` emits an advisory `skip_low_headroom` warning recommending the uniform quantized checkpoint instead (capacity-unlock splits can explicitly override when KV/fit benefits justify mixed precision).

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
